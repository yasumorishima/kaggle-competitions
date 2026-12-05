# ==== ours (yasunorim, kaggle-notes #33): "cover" head, background part ====
# Runs as a niced subprocess on the CPU while the stack's GPU stages run, so it takes no time from the stack.
# Three parts (measured in scratchpad rda_ntl1205 / pool, see #26 #33):
#  (1) svc4 refit on train + the FULL open pool (crtproduction/name-that-llm-open-pool, all rows, train-prompt regens
#      excluded as the stack does), with the stack's own 4 views and LinearSVC(C=0.5, balanced); train weight 1.0,
#      pool 0.35 (the stack's infer.py --pool recipe). The stack itself reads a prefit svc4 (ntl666 core, weight 12).
#      Why: the pool is filtered against train prompts but not against the hidden test prompts; same-topic labelled
#      passages lifted our grouped CV by +0.024 [+0.013, +0.034] (pool/p4); more pool rows = more test topics covered.
#  (2) label clean-up: for kimi-k3, gemini-3.7-flash, glm-5.3, glm-5.3-flash (external labels near chance inside the
#      external sets, rda_ntl1205/a5 a8), the decision is the mean of the pool SVC and a train-only SVC (z-scored per class,
#      mapped back to the pool SVC's scale). a8: +0.0059 [-0.001, +0.013].
#  (3) topic-matched retrieval: for each test passage, pool passages with word-TF-IDF cos >= 0.357 (the largest
#      cross-prompt similarity inside train) are its "same prompt" neighbours; per model, the max char-TF-IDF cos among
#      them, z-scored across the models found (0 when none). pool/p6: w 0.25 -> +0.0056 [-0.001, +0.010].
# Outputs one npz: ids, labels, LS_new (log-softmax of the cleaned pool SVC), LS_old (the stack's prefit svc4 log-softmax,
# or zeros when the prefit core is absent), DZ (z-scored cleaned decisions, the scale the retrieval weight was measured on),
# K (retrieval z-scores), info. Written to a temp name and renamed, so a half-written file is never read.
import argparse, gc, os, re, sys, time
import numpy as np

CLEAN = ["kimi-k3", "gemini-3.7-flash", "glm-5.3", "glm-5.3-flash"]
TOPIC_THR = 0.357
FW = frozenset("a an the and or but if while although because as so than that which who whom whose this these those it its they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from with without for of by over under between through into about is are was were be been being have has had do does did can could will would shall should may might must not no nor all any some each every both either neither other another such only also just very too more most less least here there when where why how what whether then now still yet even much many few little".split())
VIEWS = [("char", 3, 5, 250000, 1.0), ("word", 1, 3, 180000, 0.7), ("shape", 2, 6, 60000, 0.5), ("function", 1, 3, 50000, 0.5)]


def shape_view(t):
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", t)


def function_view(t):
    return " ".join(w.lower() if w.lower() in FW or not w.isalnum() else "CONTENT" for w in re.findall(r"\w+|[^\w\s]", t))


def norm_key(v):
    import unicodedata
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(v or ""))).strip()


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def zcols(D, ref=None):
    ref = D if ref is None else ref
    return (D - ref.mean(0)) / (ref.std(0) + 1e-9)


def views(fit_texts, test_texts, log):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from scipy.sparse import hstack
    A, B, char = [], [], None
    for view, lo, hi, mf, wv in VIEWS:
        prep = shape_view if view == "shape" else function_view if view == "function" else (lambda s: s)
        an = "char" if view == "shape" else "word" if view == "function" else view
        o = dict(analyzer=an, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True, min_df=2, max_features=mf, dtype=np.float32)
        if an == "word":
            o["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
        v = TfidfVectorizer(**o)
        a_ = v.fit_transform([prep(t) for t in fit_texts]); b_ = v.transform([prep(t) for t in test_texts])
        if view == "char":
            char = (a_, b_)            # l2-normalised rows: reused for the retrieval style cosine
        A.append(a_ * wv); B.append(b_ * wv)
        log(f"view {view}: {a_.shape[1]} features")
    return hstack(A, format="csr"), hstack(B, format="csr"), char


def cleaned_decisions(d_pool, d_tr, labels):
    """per-class mean of the pool SVC and the train-only SVC for CLEAN labels, on the pool SVC's per-class scale."""
    d = d_pool.copy()
    mu, sd = d_pool.mean(0), d_pool.std(0) + 1e-9
    zt = zcols(d_tr)
    for j, l in enumerate(labels):
        if l in CLEAN:
            d[:, j] = 0.5 * d_pool[:, j] + 0.5 * (zt[:, j] * sd[j] + mu[j])
    return d


def retrieval(test_texts, pool_texts, pool_y, char_pool, char_test, n_labels, log, chunk=256):
    """K (n_test, 18): per label, max char cos among pool passages on the same topic (word cos >= TOPIC_THR), z-scored
    across the labels found in that row; 0 where a label has no on-topic passage."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    rng = np.random.default_rng(0)
    smp = [pool_texts[i] for i in rng.choice(len(pool_texts), size=min(40000, len(pool_texts)), replace=False)]
    vw = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.3, sublinear_tf=True, dtype=np.float32).fit(list(test_texts) + smp)
    Wp = vw.transform(pool_texts).T.tocsr(); Wt = vw.transform(test_texts)
    Cp = char_pool.T.tocsr()
    K = np.full((len(test_texts), n_labels), np.nan)
    for s in range(0, len(test_texts), chunk):
        T = (Wt[s:s + chunk] @ Wp).toarray()
        for r in range(T.shape[0]):
            hit = np.flatnonzero(T[r] >= TOPIC_THR)
            if not len(hit):
                continue
            sty = np.asarray((char_test[s + r] @ Cp[:, hit]).todense()).ravel()
            for j in range(n_labels):
                m = pool_y[hit] == j
                if m.any():
                    K[s + r, j] = sty[m].max()
    found = np.isfinite(K)
    mu = np.nanmean(np.where(found, K, np.nan), 1, keepdims=True) if found.any() else 0
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(np.where(found, K, np.nan), 1, keepdims=True)
    Kz = np.where(found, (K - mu) / (np.nan_to_num(sd) + 1e-9), 0.0)
    Kz[found.sum(1) < 2] = 0.0
    log(f"retrieval: rows with >=1 on-topic label {(found.sum(1) >= 1).mean():.3f}, >=9 labels {(found.sum(1) >= 9).mean():.3f}")
    return np.nan_to_num(Kz)


def main():
    import pandas as pd
    from sklearn.svm import LinearSVC
    p = argparse.ArgumentParser()
    p.add_argument("--train"); p.add_argument("--test"); p.add_argument("--pool"); p.add_argument("--prefit", default="")
    p.add_argument("--readout_dir", default=""); p.add_argument("--out"); p.add_argument("--pool_cap", type=int, default=0)
    p.add_argument("--mem_gb", type=float, default=0.0)
    a = p.parse_args(); t0 = time.time()
    log = lambda *m: print(f"[cover {time.time() - t0:7.0f}s]", *m, flush=True)
    if a.mem_gb > 0:   # fail ourselves (fail-closed) rather than let the OOM killer pick a stack process
        import resource
        lim = int(a.mem_gb * 2 ** 30); resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    tr = pd.read_csv(a.train); te = pd.read_csv(a.test, dtype={"id": str})
    labels = sorted(tr.model.unique()); L2I = {l: i for i, l in enumerate(labels)}
    trt = tr.text.fillna("").astype(str).tolist(); tet = te.text.fillna("").astype(str).tolist()
    po = pd.read_parquet(a.pool, columns=["text", "model", "flag_train_prompt_regen"])
    po = po[~po.flag_train_prompt_regen.astype(bool) & po.model.isin(labels) & po.text.notna()]
    seen = {norm_key(t) for t in trt}; keep = []
    for t in po.text.values:
        k = norm_key(t); ok = bool(k) and k not in seen; keep.append(ok)
        if ok: seen.add(k)
    po = po.loc[keep]
    if a.pool_cap and len(po) > a.pool_cap:
        po = po.sample(a.pool_cap, random_state=0)
    pot = po.text.astype(str).tolist(); poy = po.model.map(L2I).to_numpy(int)
    log(f"train {len(trt)} test {len(tet)} pool {len(pot)}")
    fit_t = trt + pot; fy = np.r_[tr.model.map(L2I).to_numpy(int), poy]
    sw = np.r_[np.ones(len(trt), np.float32), np.full(len(pot), 0.35, np.float32)]
    XA, XB, (CA, CB) = views(fit_t, tet, log)
    svc = LinearSVC(C=0.5, random_state=42, max_iter=5000, class_weight="balanced").fit(XA, fy, sample_weight=sw)
    assert (svc.classes_ == np.arange(len(labels))).all()
    d_pool = svc.decision_function(XB); del svc; gc.collect()
    log("pool svc done")
    svt = LinearSVC(C=0.5, random_state=42, max_iter=5000, class_weight="balanced").fit(XA[:len(trt)], fy[:len(trt)])
    d_tr = svt.decision_function(XB); del svt, XA, XB; gc.collect()
    log("train-only svc done")
    D = cleaned_decisions(d_pool, d_tr, labels)
    K = retrieval(tet, pot, poy, CA[len(trt):], CB, len(labels), log)
    del CA, CB; gc.collect()
    LS_old = np.zeros_like(D); old_src = "none"
    if a.prefit and os.path.isdir(a.prefit) and a.readout_dir:
        sys.path.insert(0, a.readout_dir)
        from ntl660_readout import core_votes, LABELS as RL
        assert list(RL) == labels
        LS_old = core_votes(a.prefit, tet)["svc4"] / 12.0; old_src = "prefit-svc4"
    LS_new = log_softmax(D)
    assert LS_new.shape == LS_old.shape == K.shape == (len(tet), len(labels))
    assert np.isfinite(LS_new).all() and np.isfinite(LS_old).all() and np.isfinite(K).all()
    tmp = a.out + ".part.npz"
    np.savez(tmp, ids=te.id.astype(str).values.astype("U"), labels=np.array(labels).astype("U"), LS_new=LS_new, LS_old=LS_old,
             DZ=zcols(D), K=K, info=np.array(f"pool {len(pot)}; old {old_src}"))
    os.replace(tmp, a.out)
    log(f"wrote {a.out}; argmax agreement new vs old svc4 {np.mean(LS_new.argmax(1) == LS_old.argmax(1)):.3f}")


if __name__ == "__main__":
    main()
