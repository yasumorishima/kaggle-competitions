
# ==== ours (yasunorim): ntl14-dom on T4 x2 — in-domain adaptation of the all18 reader on train.csv (kaggle-notes #26, 12-26) =
# Same design as kernels/ntl14tpu/dom_main.py (JAX); this is the torch fall-back because the one batch-TPU slot is held by a
# queued kernel of another competition. Start from the all18 adapter (yasunorim/ntl13-tpu, qlr_all18/lora.pt), continue the
# same LoRA + head on train.csv rows (18-way, class-balanced). Prompt-grouped 5 folds identical to our OOF tools
# (RandomState(11) permutation of the sorted prompt ids, i % 5): adapt on 4 folds, predict the 5th -> out-of-fold logits;
# then adapt on all train rows -> adapter for the submission kernel (+ its in-sample train logits for the T4 reproduction check).
DOM_EPOCHS = float(os.environ.get("DOM_EPOCHS", "2")); DOM_LR = float(os.environ.get("DOM_LR", "1e-4")); DOM_HLR = 3 * DOM_LR

def main_dom():
    if WORLD > 1: dist.init_process_group("nccl" if CUDA else "gloo", timeout=datetime.timedelta(hours=3))
    if CUDA: torch.cuda.set_device(DEV)
    from transformers import AutoModel, AutoConfig, AutoTokenizer
    os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True); BASE = find_base(); log("base", BASE, "world", WORLD)
    trf = sorted(glob.glob(f"{IN}/**/name-that-llm/train.csv", recursive=True)); tr_ = pd.read_csv(trf[0])
    if SMOKE: tr_ = tr_[tr_.prompt_id.isin(sorted(tr_.prompt_id.unique())[:SMOKE])].reset_index(drop=True)   # local test only
    cls = sorted(pd.read_csv(trf[0]).model.unique()); K = len(cls); assert K == 18
    y = np.searchsorted(cls, tr_.model.values); g = tr_.prompt_id.values
    up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    X = tok(list(tr_.text.values), truncation=True, max_length=MAXLEN)["input_ids"]; PAD = int(tok.pad_token_id)
    for r_ in range(WORLD):
        if r_ == RANK:
            if SMOKE and os.environ.get("QLR_TINY"): bb = AutoModel.from_config(AutoConfig.from_pretrained(BASE))
            elif CUDA: bb = AutoModel.from_pretrained(BASE, dtype=torch.float16, device_map={"": LOCAL}, low_cpu_mem_usage=True)
            else: bb = AutoModel.from_pretrained(BASE, dtype=torch.float32)
            bb = (bb.half() if CUDA else bb.float()).to(DEV)
        if WORLD > 1: dist.barrier()
    for q in bb.parameters(): q.requires_grad_(False)
    torch.manual_seed(0); inject(bb); bb.config.use_cache = False
    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net = Reader(bb, K).to(DEV)
    for n_, q in net.named_parameters():
        if n_.endswith(".A") or n_.endswith(".B"): q.data = q.data.float()
    trainable = [q for n_, q in net.named_parameters() if q.requires_grad]; names = [n_ for n_, q in net.named_parameters() if q.requires_grad]
    assert all(is_tr(n_) for n_ in names)
    ini = sorted(glob.glob(f"{IN}/**/qlr_all18/lora.pt", recursive=True)); assert len(ini) == 1, ini
    sd0 = torch.load(ini[0], map_location="cpu"); assert set(sd0) == set(names), "adapter keys differ"
    log("start adapter", ini[0], len(sd0))
    def reset():
        net.load_state_dict({k: v.to(DEV) for k, v in sd0.items()}, strict=False)
        for n_, q in net.named_parameters():
            if n_.startswith("head."): q.data = q.data.float() if not CUDA else q.data
    heads = [q for n_, q in net.named_parameters() if n_.startswith("head.")]; loras = [q for q in trainable if all(q is not h for h in heads)]
    cw = torch.tensor(len(y) / (K * np.bincount(y, minlength=K)), dtype=torch.float32, device=DEV)
    lossf = torch.nn.CrossEntropyLoss(weight=cw, reduction="sum"); AMP = CUDA; MB = [BS // WORLD]
    def batch(idx):
        L = max(len(X[i]) for i in idx); ids = np.full((len(idx), L), PAD, np.int64); m = np.zeros((len(idx), L), np.int64)
        for r_, i in enumerate(idx): ids[r_, :len(X[i])] = X[i]; m[r_, :len(X[i])] = 1
        return torch.from_numpy(ids).to(DEV), torch.from_numpy(m).to(DEV)
    def predict(rows, tag, bs=16):
        net.eval(); srt = rows[np.argsort([len(X[i]) for i in rows])]; mine = srt[RANK::WORLD]; out = np.zeros((len(mine), K), np.float32)
        with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=AMP):
            for s in range(0, len(mine), bs):
                ids, m = batch(mine[s:s + bs]); out[s:s + bs] = net(ids, m).float().cpu().numpy()
        np.save(f"{TMP}/p_{tag}_r{RANK}.npy", out); np.save(f"{TMP}/i_{tag}_r{RANK}.npy", mine)
        if WORLD > 1: dist.barrier()
        full = {}
        for r_ in range(WORLD):
            for i, v in zip(np.load(f"{TMP}/i_{tag}_r{r_}.npy"), np.load(f"{TMP}/p_{tag}_r{r_}.npy")): full[int(i)] = v
        if WORLD > 1: dist.barrier()
        net.train(); return np.stack([full[int(i)] for i in rows])
    def bacc(L_, rows):
        pr = L_.argmax(1); yy = y[rows]; return round(float(np.mean([np.mean(pr[yy == k] == k) for k in range(K) if (yy == k).any()])), 4)
    def agree(ok):
        t = torch.tensor([float(ok)], device=DEV)
        if WORLD > 1: dist.all_reduce(t)
        return bool(t[0].item() >= WORLD - 0.5)
    def adapt(rows, seed, tag):
        reset(); opt = torch.optim.AdamW([{"params": loras, "lr": DOM_LR}, {"params": heads, "lr": DOM_HLR}], weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=AMP); steps = max(1, int(DOM_EPOCHS * len(rows) / BS)); warm = max(1, int(0.06 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.02, (steps - s) / max(1, steps - warm))))
        rs = np.random.RandomState(seed); order = np.concatenate([rs.permutation(rows) for _ in range(int(math.ceil(DOM_EPOCHS)) + 1)])
        s = 0; nbad = 0; run = None; t0 = time.time(); j = 0
        while s < steps:
            gidx = order[j * BS:(j + 1) * BS]; j += 1; mine = gidx[RANK::WORLD]; wsum = float(cw[torch.from_numpy(y[gidx]).to(DEV)].sum()); lsum = 0.0; oom = False
            opt.zero_grad(set_to_none=True)
            try:
                for a in range(0, len(mine), MB[0]):
                    idx = mine[a:a + MB[0]]; ids, m = batch(idx)
                    with torch.autocast(DEV.type, dtype=torch.float16, enabled=AMP): lg = net(ids, m)
                    loss = lossf(lg.float(), torch.from_numpy(y[idx]).to(DEV)) / wsum; scaler.scale(loss).backward(); lsum += float(loss.detach()); del lg, loss
            except torch.OutOfMemoryError:
                oom = True; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            t = torch.tensor([1.0 if oom else 0.0, 0.0 if math.isfinite(lsum) else 1.0], device=DEV)
            if WORLD > 1: dist.all_reduce(t)
            if t[0].item() > 0:
                assert MB[0] > 1, "OOM at micro batch 1"; MB[0] //= 2; log("OOM -> micro", MB[0]); j -= 1; continue
            if t[1].item() > 0:
                opt.zero_grad(set_to_none=True); nbad += 1; s += 1; sched.step()
                if AMP: scaler.update(scaler.get_scale() / 2)
                continue
            for q in trainable:
                if q.grad is None: q.grad = torch.zeros_like(q)
            if WORLD > 1:
                flat = torch.cat([q.grad.reshape(-1) for q in trainable]); dist.all_reduce(flat); o = 0
                for q in trainable: n_ = q.numel(); q.grad.copy_(flat[o:o + n_].view_as(q)); o += n_
                lt = torch.tensor([lsum], device=DEV); dist.all_reduce(lt); lsum = float(lt.item())
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(trainable, 1.0); scaler.step(opt); scaler.update(); sched.step(); s += 1
            run = lsum if run is None else 0.95 * run + 0.05 * lsum
            if s % 100 == 1 or s == steps: log(tag, f"step {s}/{steps} loss {run:.4f} bad {nbad} {(time.time() - t0) / s:.2f} s/step")
        assert nbad < max(5, steps // 10), "too many non-finite steps"
        return dict(steps=steps, loss_end=round(run, 4), bad=nbad, micro=MB[0], minutes=round((time.time() - t0) / 60, 1))
    allr = np.arange(len(y)); reset(); L0 = predict(allr, "before"); log("BEFORE (all18 as loaded) train bacc", bacc(L0, allr))
    if RANK == 0: np.save(f"{OUT}/before_logits.npy", L0)
    O = np.zeros((len(y), K), np.float32); info = []
    for k in range(5):
        te = np.where(fold == k)[0]; inf = adapt(np.where(fold != k)[0], 100 + k, f"fold{k}"); O[te] = predict(te, f"f{k}")
        inf.update(fold=k, bacc_fold=bacc(O[te], te), before_fold=bacc(L0[te], te)); info.append(inf); log("fold", json.dumps(inf))
        if RANK == 0: np.save(f"{OUT}/oof_logits_partial.npy", O)
    inf = adapt(allr, 999, "full"); Lf = predict(allr, "full")
    if RANK == 0:
        np.save(f"{OUT}/oof_logits.npy", O); np.save(f"{OUT}/full_train_logits.npy", Lf); torch.save(lora_state(net), f"{OUT}/lora.pt")
        rep = dict(epochs=DOM_EPOCHS, lr=DOM_LR, hlr=DOM_HLR, bs=BS, folds=info, full=inf, oof_bacc=bacc(O, allr), before=bacc(L0, allr),
                   full_insample=bacc(Lf, allr), nonfinite=int((~np.isfinite(O)).sum()), classes=list(cls), start=ini[0],
                   minutes=round((time.time() - T0) / 60, 1))
        pd.DataFrame({"id": tr_.id.values}).to_csv(f"{OUT}/train_ids.csv", index=False); json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1)
        log(json.dumps({k: v for k, v in rep.items() if k != "classes"}))
    if WORLD > 1: dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__":
    main_dom()
