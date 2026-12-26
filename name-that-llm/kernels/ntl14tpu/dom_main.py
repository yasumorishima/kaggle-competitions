
# ==== ours (yasunorim): ntl14-dom — in-domain adaptation of the all18 reader on train.csv (kaggle-notes #26, 12-26) ==========
# Why: every LLM reader so far learned from the Open Pool only. The pool's generation settings differ from the competition's
# (sources, proxies, reasoning effort), and the remaining loss is inside gpt-5.x and gemini-flash, whose differences are
# subtle enough to be setting-dependent. train.csv is the only text made by the organisers' own pipeline (as is test).
# What: start from the all18 adapter (ntl13-tpu), continue the same LoRA on train.csv rows with an 18-way class-balanced
# loss. Prompt-grouped 5 folds identical to our OOF (np.random.RandomState(11) permutation of the sorted prompt ids, i % 5):
# for each fold, adapt on the other 4 and predict the held-out fold -> out-of-fold train logits. Then adapt on all of
# train.csv -> the adapter for the submission kernel. Variants differ only in epochs / learning rate.
# Output (/kaggle/working/dom_<variant>): oof_logits.npy (train order), lora.pt (all-train adapter), report.json.
DOM_VARIANTS = [dict(name="e2", epochs=2, lr=5e-5), dict(name="e4", epochs=4, lr=5e-5), dict(name="e2h", epochs=2, lr=1.5e-4)]

def dom(c, fz, BASE, mesh):
    from transformers import AutoTokenizer
    trf = sorted(glob.glob(f"{IN}/**/name-that-llm/train.csv", recursive=True)); tr_ = pd.read_csv(trf[0])
    if SMOKE: tr_ = tr_[tr_.prompt_id.isin(sorted(tr_.prompt_id.unique())[:SMOKE])].reset_index(drop=True)   # local test only
    cls = sorted(tr_.model.unique()); K = len(cls); y = np.searchsorted(cls, tr_.model.values); g = tr_.prompt_id.values
    up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    X = tok(list(tr_.text.values), truncation=True, max_length=MAXLEN)["input_ids"]; PAD = int(tok.pad_token_id)
    ini = sorted(glob.glob(f"{IN}/**/qlr_all18/lora.pt", recursive=True)); assert len(ini) == 1, ini
    repl, shard = NamedSharding(mesh, P()), NamedSharding(mesh, P("d"))
    tr0 = put_big(from_torch(torch.load(ini[0], map_location="cpu"), c), repl); log("dom started from", ini[0])
    cnt = np.bincount(y, minlength=K); cwj = jax.device_put((len(y) / (K * cnt)).astype(np.float32), repl)
    def lossfn(tr, fz, ids, mask, yy, key):
        lp = jax.nn.log_softmax(forward(tr, fz, c, ids, mask, key), -1); w = cwj[yy]
        return -(w * lp[jnp.arange(len(yy)), yy]).sum() / w.sum()
    @functools.partial(jax.jit, static_argnums=())
    def step(tr, mo, ve, fz, s, ids, mask, yy, lam, lr0):
        l, gr = jax.value_and_grad(lossfn)(tr, fz, ids, mask, yy, jax.random.fold_in(jax.random.PRNGKey(2), s))
        gn = jnp.sqrt(sum(jnp.sum(q * q) for q in jax.tree.leaves(gr))); ok = jnp.isfinite(l) & jnp.isfinite(gn)
        gr = jax.tree.map(lambda q: q * jnp.minimum(1.0, 1.0 / (gn + 1e-6)), gr); t = s + 1.0
        mo2 = jax.tree.map(lambda a, q: 0.9 * a + 0.1 * q, mo, gr); ve2 = jax.tree.map(lambda a, q: 0.999 * a + 0.001 * q * q, ve, gr)
        lr = dict(A=lr0, B=lr0, head=3.0 * lr0)
        new = {k: jax.tree.map(lambda p, a, b: p * (1 - lam * lr[k] * 0.01) - lam * lr[k] * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8),
                               tr[k], mo2[k], ve2[k]) for k in tr}
        pick = lambda n, o: jax.tree.map(lambda a, b: jnp.where(ok, a, b), n, o)
        return pick(new, tr), pick(mo2, mo), pick(ve2, ve), l
    pj = jax.jit(lambda tr, fz, ids, mask: forward(tr, fz, c, ids, mask))
    def batch(idx, n):
        ids = np.full((n, MAXLEN), PAD, np.int32); m = np.zeros((n, MAXLEN), np.int32)
        for r_, i in enumerate(idx): ids[r_, :len(X[i])] = X[i]; m[r_, :len(X[i])] = 1
        return jax.device_put(ids, shard), jax.device_put(m, shard)
    def predict(tr, rows, n=64):
        o = np.zeros((len(rows), K), np.float32)
        for s in range(0, len(rows), n):
            ix = rows[s:s + n]; ids, m = batch(ix, n); o[s:s + len(ix)] = np.asarray(pj(tr, fz, ids, m))[:len(ix)]
        return o
    def bacc(L_, rows):
        pr = L_.argmax(1); yy = y[rows]; return round(float(np.mean([np.mean(pr[yy == k] == k) for k in range(K) if (yy == k).any()])), 4)
    def adapt(rows, epochs, lr0, seed):
        rs = np.random.RandomState(seed); order = np.concatenate([rs.permutation(rows) for _ in range(epochs + 1)])
        steps = int(epochs * len(rows) / BS); warm = max(1, int(0.06 * steps)); tr = tr0
        mo = jax.tree.map(jnp.zeros_like, tr); ve = jax.tree.map(jnp.zeros_like, tr); L_ = []
        for s in range(steps):
            idx = order[s * BS:(s + 1) * BS]; ids, m = batch(idx, BS); lam = min((s + 1) / warm, max(0.02, (steps - s) / max(1, steps - warm)))
            tr, mo, ve, l = step(tr, mo, ve, fz, jnp.float32(s), ids, m, jax.device_put(y[idx].astype(np.int32), shard), jnp.float32(lam), jnp.float32(lr0)); L_.append(l)
        v = np.array(jax.device_get(L_), np.float64); return tr, steps, float(np.nanmean(v[-50:])), int((~np.isfinite(v)).sum())
    allr = np.arange(len(y)); L0 = predict(tr0, allr); log("dom BEFORE (all18 as loaded) train bacc", bacc(L0, allr))
    os.makedirs(f"{OUT}_dom", exist_ok=True); np.save(f"{OUT}_dom/before_logits.npy", L0)
    summary = dict(before=bacc(L0, allr), folds=fold.tolist()[:5])
    for V in DOM_VARIANTS:
        t_v = time.time(); out = f"{OUT}_dom_{V['name']}"; os.makedirs(out, exist_ok=True); O = np.zeros((len(y), K), np.float32); info = []
        for k in range(5):
            te = np.where(fold == k)[0]; trr = np.where(fold != k)[0]
            trk, st, ll, nb = adapt(trr, V["epochs"], V["lr"], 100 + k); O[te] = predict(trk, te)
            info.append(dict(fold=k, steps=st, loss_end=round(ll, 4), bad=nb, bacc_fold=bacc(O[te], te), before_fold=bacc(L0[te], te)))
            log("dom", V["name"], json.dumps(info[-1]))
        np.save(f"{out}/oof_logits.npy", O)
        trf_, st, ll, nb = adapt(allr, V["epochs"], V["lr"], 999); torch.save(to_torch(trf_, c), f"{out}/lora.pt")
        np.save(f"{out}/full_train_logits.npy", predict(trf_, allr))   # in-sample; only for the T4 reproduction check
        rep = dict(variant=V, folds=info, oof_bacc=bacc(O, allr), before=bacc(L0, allr), full_steps=st, full_loss_end=round(ll, 4), full_bad=nb,
                   nonfinite=int((~np.isfinite(O)).sum()), classes=list(cls), minutes=round((time.time() - t_v) / 60, 1))
        json.dump(rep, open(f"{out}/report.json", "w"), indent=1); log("dom done", json.dumps({k: rep[k] for k in ("variant", "oof_bacc", "before", "minutes")}))
        summary[V["name"]] = rep["oof_bacc"]
    pd.DataFrame({"id": tr_.id.values}).to_csv(f"{OUT}_dom/train_ids.csv", index=False); json.dump(summary, open(f"{OUT}_dom/summary.json", "w"))

def main_dom():
    log("jax", jax.__version__, len(jax.devices())); assert os.environ.get("QLR_F32") or jax.default_backend() == "tpu", jax.default_backend()
    BASE = find_base(); log("base", BASE); mesh = Mesh(np.array(jax.devices()), ("d",)); assert BS % len(jax.devices()) == 0
    c, fz = load_backbone(BASE); fz = put_big(fz, NamedSharding(mesh, P())); log("backbone on", len(jax.devices()), "devices")
    dom(c, fz, BASE, mesh)
if __name__ == "__main__":
    main_dom()
