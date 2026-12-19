# ==== ours (yasunorim): ntl10 own Qwen3-4B LoRA reader, fine-tuned on the Open Pool v19 only (kaggle-notes #26, 12-19) ====
# Why: the 1.7B reader of ntl9 (kernels/ntl9/qlr_train.py) scored 0.543 alone and +0.103 on top of p18famev on the
# prompt-grouped OOF (tools/dbt_oof.py). Gate "+0.03 or more -> go to 4B" passed, so this is the same reader on Qwen3-4B-base.
# Same data, same rows (6,000 per model), same LoRA r16/alpha32 on all 7 projections, maxlen 256, global batch 16, 1 epoch.
# What is new here (own code): 4B is ~2.6x the compute of 1.7B (353 min on one T4), so one T4 would need ~15 h > the 12 h
# limit. This worker runs data-parallel on the two T4s of a "T4 x2" session (torchrun, one process per GPU, own gradient
# all-reduce of the LoRA/head grads only; no DDP wrapper, no peft), so ~6.5 h is expected. Safety nets:
#   - every step both ranks agree on (ok, stop) through one tiny all-reduce before the gradient all-reduce, so an OOM or a
#     non-finite loss on one rank skips the step on both instead of hanging the collective;
#   - on OOM the per-rank micro batch is halved and gradient accumulation doubled, so the global batch stays 16;
#   - the step count is set from the measured speed and QLR_BUDGET_H (default 11 h), and a deadline stops training in time
#     to predict and save;
#   - resume.pt (LoRA, head, optimizer, scaler, step) is saved every 500 steps; a second kernel that mounts this kernel's
#     output finds it (QLR_RESUME=1) and continues the same schedule from that step.
# TPU is not used: on the Kaggle TPU v5e-8 image torch_xla segfaults and there is no keras (12-12, ntl8), and a Qwen3
# port to JAX is not something that fits before the deadline; the inference side runs on a T4 anyway.
# train.csv is NOT used for fitting, so the reader's train.csv scores are out-of-sample (tools/dbt_oof.py reads them).
# Output (/kaggle/working/qlr): lora.pt (LoRA A/B + head, fp32), report.json, train_logits.npy, train_ids.csv, resume.pt.
import os, sys, time, glob, json, math, pickle, datetime
T0 = float(os.environ.get("QLR_T0", time.time()))
MAXLEN, PER, BS, LR, HLR, EPOCHS, HOLD, R, ALPHA = 256, 6000, 16, 2e-4, 1e-3, 1.0, 0.03, 16, 32
BUDGET_S = float(os.environ.get("QLR_BUDGET_H", "11.0")) * 3600
IN = os.environ.get("QLR_IN", "/kaggle/input"); OUT = os.environ.get("QLR_OUT", "/kaggle/working/qlr")
TMP = os.environ.get("QLR_TMP", "/kaggle/tmp/qlr4"); SIZE = os.environ.get("QLR_SIZE", "4b")
SMOKE = int(os.environ.get("QLR_SMOKE", "0")); STOP_AFTER = int(os.environ.get("QLR_STOP_AFTER", "0")); CKPT_EVERY = int(os.environ.get("QLR_CKPT", "500"))
import numpy as np, pandas as pd, torch, torch.distributed as dist
RANK = int(os.environ.get("RANK", "0")); WORLD = int(os.environ.get("WORLD_SIZE", "1")); LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
CUDA = torch.cuda.is_available()
DEV = torch.device(f"cuda:{LOCAL}") if CUDA else torch.device("cpu")
def log(*a, all_ranks=False):
    if RANK == 0 or all_ranks: print(f"[{time.time() - T0:7.0f}s r{RANK}]", *a, flush=True)

def find_base():
    if os.environ.get("QLR_BASE"): return os.environ["QLR_BASE"]
    c = sorted({os.path.dirname(p) for p in glob.glob(f"{IN}/**/config.json", recursive=True)
                if "qwen" in p.lower() and f"/{SIZE}-base/" in p.lower()}, key=len)
    assert c, f"no qwen3 {SIZE}-base under {IN}"; return c[0]

# ---- own LoRA (same as ntl9) ----------------------------------------------------------------------------------------------
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
class LoRA(torch.nn.Module):
    def __init__(self, base, r=R, alpha=ALPHA, p=0.05):
        super().__init__(); self.base = base; self.s = alpha / r; self.drop = torch.nn.Dropout(p)
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.s
def inject(model):
    n = 0
    for name, mod in list(model.named_modules()):
        for ch, sub in list(mod.named_children()):
            if ch in TARGETS and isinstance(sub, torch.nn.Linear):
                setattr(mod, ch, LoRA(sub)); n += 1
    return n
class Reader(torch.nn.Module):
    def __init__(self, bb, K):
        super().__init__(); self.bb = bb; self.head = torch.nn.Linear(bb.config.hidden_size, K)
    def forward(self, ids, mask):
        h = self.bb(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype); v = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(v.float())
def is_tr(n): return n.endswith(".A") or n.endswith(".B") or n.startswith("head.")
def lora_state(net): return {k: v.detach().float().cpu() for k, v in net.state_dict().items() if is_tr(k)}

# ---- data (rank 0 only; the others read the pickle) -----------------------------------------------------------------------
def prepare(BASE):
    from transformers import AutoTokenizer
    pf = sorted(glob.glob(f"{IN}/**/ntl_open_pool.parquet", recursive=True)); assert pf, "no ntl_open_pool.parquet"
    p = pd.read_parquet(pf[0], columns=_COLS); assert len(p) >= N_V19; p = p.iloc[:N_V19]
    if not SMOKE:
        sha = _ordered_sha(p); assert sha == PREFIX_SHA, f"pool prefix differs from v19 ({sha[:12]})"
    p = p[(~p.flag_train_prompt_regen.astype(bool)) & (~p.flag_near_train_prompt.astype(bool)) & (p.max_cos_train < 0.5)
          & (p.max_sim_train_prompt < 0.5) & p.n_words.between(35, 300)].reset_index(drop=True)
    trf = sorted(glob.glob(f"{IN}/**/name-that-llm/train.csv", recursive=True)) or sorted(glob.glob(f"{IN}/**/train.csv", recursive=True))
    assert trf, "no train.csv"; tr = pd.read_csv(trf[0]); cls = sorted(tr.model.unique()); K = len(cls); assert K == 18, K
    p = p[p.model.isin(cls)]
    ug = np.array(sorted(p.prompt_group.astype(str).unique())); rs = np.random.RandomState(0)
    hold_g = set(rs.choice(ug, max(1, int(HOLD * len(ug))), replace=False)); ish = p.prompt_group.astype(str).isin(hold_g).values
    per = SMOKE or PER
    fit = pd.concat([d.sample(min(per, len(d)), random_state=1) for _, d in p[~ish].groupby("model")])
    hold = pd.concat([d.sample(min(max(20, per // 20), len(d)), random_state=1) for _, d in p[ish].groupby("model")])
    yf = np.searchsorted(cls, fit.model.values); yh = np.searchsorted(cls, hold.model.values); ytr = np.searchsorted(cls, tr.model.values)
    log("pool after filter", len(p), "fit", len(fit), "hold", len(hold), "per class", dict(zip(cls, np.bincount(yf, minlength=K).tolist())))
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    enc = lambda t: tok(list(t), truncation=True, max_length=MAXLEN)["input_ids"]
    order = np.concatenate([rs.permutation(len(fit)) for _ in range(int(math.ceil(EPOCHS)) + 1)])
    D = dict(cls=cls, Xf=enc(fit.text.values), Xh=enc(hold.text.values), Xt=enc(tr.text.values), yf=yf, yh=yh, ytr=ytr,
             tr_ids=tr.id.values, order=order, pad=int(tok.pad_token_id))
    log("tokenized", len(D["Xf"]), len(D["Xh"]), len(D["Xt"]))
    return D

def find_resume():
    if os.environ.get("QLR_RESUME", "0") != "1": return None
    c = sorted(glob.glob(f"{IN}/**/qlr/resume.pt", recursive=True)); return c[0] if c else None

def main():
    if WORLD > 1:
        dist.init_process_group("nccl" if CUDA else "gloo", timeout=datetime.timedelta(hours=3))
    if CUDA: torch.cuda.set_device(DEV)
    import transformers
    from transformers import AutoModel, AutoConfig
    log("torch", torch.__version__, "transformers", transformers.__version__, "world", WORLD,
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if CUDA else "cpu")
    os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
    BASE = find_base(); log("base", BASE)
    if RANK == 0:
        D = prepare(BASE); pickle.dump(D, open(f"{TMP}/data.pkl", "wb"))
    if WORLD > 1: dist.barrier()
    if RANK != 0: D = pickle.load(open(f"{TMP}/data.pkl", "rb"))
    cls, Xf, Xh, Xt, yf, yh, ytr, order, PAD = (D[k] for k in ("cls", "Xf", "Xh", "Xt", "yf", "yh", "ytr", "order", "pad"))
    K = len(cls)
    cnt = np.bincount(yf, minlength=K); cw = torch.tensor(len(yf) / (K * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)

    # ---- model: ranks load one after the other (host RAM), straight onto their own GPU ---------------------------------
    for r_ in range(WORLD):
        if r_ == RANK:
            if SMOKE and os.environ.get("QLR_TINY"):
                bb = AutoModel.from_config(AutoConfig.from_pretrained(BASE))
            elif CUDA:
                bb = AutoModel.from_pretrained(BASE, dtype=torch.float16, device_map={"": LOCAL}, low_cpu_mem_usage=True)
            else:
                bb = AutoModel.from_pretrained(BASE, dtype=torch.float32)
            bb = (bb.half() if CUDA else bb.float()).to(DEV); log("loaded backbone", all_ranks=True)
        if WORLD > 1: dist.barrier()
    for q in bb.parameters(): q.requires_grad_(False)
    torch.manual_seed(0); nl = inject(bb); bb.config.use_cache = False
    try: bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception as e: log("no grad checkpointing:", repr(e))
    torch.manual_seed(1); net = Reader(bb, K).to(DEV)
    tnames = [n_ for n_, q in net.named_parameters() if q.requires_grad]
    for n_, q in net.named_parameters():
        if n_.endswith(".A") or n_.endswith(".B"): q.data = q.data.float()
    trainable = [q for n_, q in net.named_parameters() if q.requires_grad]
    assert all(is_tr(n_) for n_ in tnames), "unexpected trainable parameter"
    if WORLD > 1:   # identical start on every rank
        for q in trainable: dist.broadcast(q.data, 0)
    log("lora layers", nl, "trainable params", sum(q.numel() for q in trainable))

    def batch(X, idx):
        L = max(len(X[i]) for i in idx); ids = np.full((len(idx), L), PAD, np.int64); m = np.zeros((len(idx), L), np.int64)
        for r_, i in enumerate(idx): ids[r_, :len(X[i])] = X[i]; m[r_, :len(X[i])] = 1
        return torch.from_numpy(ids).to(DEV), torch.from_numpy(m).to(DEV)
    AMP = CUDA
    def predict(X, bs=16):
        # each rank scores a strided share of the length-sorted rows; rank 0 gathers through files
        net.eval(); srt = np.argsort([len(x) for x in X]); mine = srt[RANK::WORLD]; out = np.zeros((len(mine), K), np.float32)
        with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=AMP):
            for s in range(0, len(mine), bs):
                ids, m = batch(X, mine[s:s + bs]); out[s:s + bs] = net(ids, m).float().cpu().numpy()
        np.save(f"{TMP}/pred_r{RANK}.npy", out); np.save(f"{TMP}/pidx_r{RANK}.npy", mine)
        if WORLD > 1: dist.barrier()
        full = np.zeros((len(X), K), np.float32)
        for r_ in range(WORLD): full[np.load(f"{TMP}/pidx_r{r_}.npy")] = np.load(f"{TMP}/pred_r{r_}.npy")
        if WORLD > 1: dist.barrier()   # nobody overwrites the files before everyone has read them
        net.train(); return full
    def bacc(lg, y): pr = lg.argmax(1); return float(np.mean([np.mean(pr[y == k] == k) for k in range(K) if (y == k).any()]))

    heads = [q for n_, q in net.named_parameters() if n_.startswith("head.")]; loras = [q for q in trainable if all(q is not h for h in heads)]
    opt = torch.optim.AdamW([{"params": loras, "lr": LR}, {"params": heads, "lr": HLR}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP); lossf = torch.nn.CrossEntropyLoss(weight=cw, reduction="sum")
    MB = [BS // WORLD]   # per-rank micro batch; ACC = (BS // WORLD) // MB
    def agree(ok, stop=0.0):
        t = torch.tensor([float(ok), float(stop)], device=DEV)
        if WORLD > 1: dist.all_reduce(t)
        return bool(t[0].item() >= WORLD - 0.5), bool(t[1].item() > 0.5)
    def step(gidx, stop=False):
        # gidx: the global batch (BS rows). Rank r takes rows r, r+W, ...; then micro batches of MB with accumulation.
        mine = gidx[RANK::WORLD]; wsum = float(cw[torch.from_numpy(yf[gidx]).to(DEV)].sum()); ok = 1.0; lsum = 0.0
        opt.zero_grad(set_to_none=True)
        try:
            for s in range(0, len(mine), MB[0]):
                idx = mine[s:s + MB[0]]; ids, m = batch(Xf, idx); yb = torch.from_numpy(yf[idx]).to(DEV)
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=AMP):
                    lg = net(ids, m)
                loss = lossf(lg.float(), yb) / wsum   # weighted mean over the GLOBAL batch, after the sum over ranks
                scaler.scale(loss).backward(); lsum += float(loss.detach())
                del lg, loss
            if not math.isfinite(lsum): ok = 0.0
        except torch.OutOfMemoryError:
            ok = -1.0; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache() if CUDA else None
        allok, stp = agree(1.0 if ok > 0 else 0.0, stop)
        oom = torch.tensor([1.0 if ok < 0 else 0.0], device=DEV)
        if WORLD > 1: dist.all_reduce(oom)
        if not allok:
            opt.zero_grad(set_to_none=True)
            if oom.item() > 0: return "oom", stp
            if AMP: scaler.update(scaler.get_scale() / 2)   # same on every rank: a non-finite step halves the scale
            return float("nan"), stp
        for q in trainable:
            if q.grad is None: q.grad = torch.zeros_like(q)
        if WORLD > 1:
            flat = torch.cat([q.grad.reshape(-1) for q in trainable]); dist.all_reduce(flat); o = 0
            for q in trainable: n_ = q.numel(); q.grad.copy_(flat[o:o + n_].view_as(q)); o += n_
            lt = torch.tensor([lsum], device=DEV); dist.all_reduce(lt); lsum = float(lt.item())
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(trainable, 1.0); scaler.step(opt); scaler.update()
        return lsum, stp

    res = find_resume(); s0 = 0; steps = None
    if res:
        st = torch.load(res, map_location="cpu", weights_only=False)
        net.load_state_dict({k: v.to(DEV) for k, v in st["lora"].items()}, strict=False)
        opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"]) if AMP and st.get("scaler") else None
        s0, steps, MB[0] = st["step"], st["steps"], st["mb"]; log("resumed from", res, "at step", s0, "of", steps, "mb", MB[0])
    net.train()
    log("gradient checkpointing", getattr(bb, "is_gradient_checkpointing", "?"), "training", bb.training)
    # timing on real batches with lr 0 (no update); the longest rows first so an OOM shows here
    base_lr = [LR, HLR]   # not the lr stored in a resumed optimizer state (that one is already scheduled)
    for g_ in opt.param_groups: g_["lr"] = 0.0
    longest = np.argsort([-len(x) for x in Xf])[:BS]
    while True:
        r_ = step(longest)[0]
        if r_ == "oom":
            assert MB[0] > 1, "OOM at micro batch 1"; MB[0] //= 2; log("OOM -> per-rank micro batch", MB[0]); continue
        break
    if CUDA: torch.cuda.synchronize()
    t = time.time()
    for j in range(3): l0 = step(order[(j + 1) * BS:(j + 2) * BS])[0]
    if CUDA: torch.cuda.synchronize()
    SPS = (time.time() - t) / 3
    assert l0 != "oom" and math.isfinite(l0), f"timing step failed ({l0})"
    for g_, b_ in zip(opt.param_groups, base_lr): g_["lr"] = b_
    pred_s = SPS * (len(Xh) + len(Xt)) / BS * 0.7 + 900
    planned = int(EPOCHS * len(Xf) / BS)
    if steps is None:
        avail = BUDGET_S - (time.time() - T0) - pred_s; steps = max(1, min(planned, int(avail / SPS)))
    warm = max(1, int(0.05 * steps))
    log(f"{SPS:.2f} s/step (global batch {BS}, {WORLD} ranks x micro {MB[0]}); planned {planned} steps, running {steps} "
        f"from {s0}; expect {(steps - s0) * SPS / 3600:.1f} h of training; mem/GPU "
        f"{torch.cuda.max_memory_allocated(DEV) / 2**30 if CUDA else 0:.1f} GiB")
    lam = lambda s: min((s + 1) / warm, max(0.02, (steps - s) / max(1, steps - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    for _ in range(s0): sched.step()
    deadline = T0 + BUDGET_S - pred_s; run = None; nbad = 0; noom = 0; t0 = time.time(); s = s0; done = s0
    def save_resume(s_next):
        if RANK == 0:
            torch.save(dict(lora=lora_state(net), opt=opt.state_dict(), scaler=scaler.state_dict() if AMP else None,
                            step=s_next, steps=steps, mb=MB[0]), f"{OUT}/resume.pt.tmp")
            os.replace(f"{OUT}/resume.pt.tmp", f"{OUT}/resume.pt"); torch.save(lora_state(net), f"{OUT}/lora.pt")
    while s < steps:
        l, stp = step(order[s * BS:(s + 1) * BS], stop=(RANK == 0 and time.time() > deadline))
        if l == "oom":
            noom += 1; assert MB[0] > 1, "OOM at micro batch 1"; MB[0] //= 2; log("OOM at step", s, "-> micro", MB[0]); continue
        sched.step(); s += 1; done = s
        if not math.isfinite(l): nbad += 1
        else: run = l if run is None else 0.98 * run + 0.02 * l
        if s % 200 == 1 or s == steps:
            log(f"step {s}/{steps} loss {run} bad {nbad} {(time.time() - t0) / max(1, s - s0):.2f} s/step")
        if s % CKPT_EVERY == 0: save_resume(s)
        if stp: log("deadline reached at step", s); break
        if STOP_AFTER and s - s0 >= STOP_AFTER: log("QLR_STOP_AFTER reached at step", s); break
    save_resume(done)
    Lh = predict(Xh); Lt = predict(Xt)
    if RANK == 0:
        rep = dict(model=f"qwen3-{SIZE}-base+own-lora", base=BASE, r=R, alpha=ALPHA, maxlen=MAXLEN, fit_rows=len(Xf), steps=done,
                   steps_planned=steps, finished=bool(done >= steps), resumed_from=s0, world=WORLD, micro=MB[0], bs=BS,
                   s_per_step=round(SPS, 3), bad_steps=nbad, oom_events=noom, hold_rows=len(Xh),
                   nonfinite_logits=int((~np.isfinite(Lt)).sum() + (~np.isfinite(Lh)).sum()),
                   hold_acc=round(float((Lh.argmax(1) == yh).mean()), 4), hold_bacc=round(bacc(Lh, yh), 4),
                   train_bacc=round(bacc(Lt, ytr), 4), classes=list(cls), minutes=round((time.time() - T0) / 60, 1))
        rep["train_recall"] = {c: round(float(np.mean(Lt.argmax(1)[ytr == k] == k)), 3) for k, c in enumerate(cls)}
        log(json.dumps(rep))
        np.save(f"{OUT}/train_logits.npy", Lt); pd.DataFrame({"id": D["tr_ids"]}).to_csv(f"{OUT}/train_ids.csv", index=False)
        torch.save(lora_state(net), f"{OUT}/lora.pt"); json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1)
        log("saved", sorted(os.listdir(OUT)))
    if WORLD > 1: dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__":
    main()
