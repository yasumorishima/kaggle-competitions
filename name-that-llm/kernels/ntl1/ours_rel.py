# ==== ours (yasunorim, kaggle-notes #29): prompt-relative stylometric head ("rel"), background part ====
# Runs as a niced, single-threaded subprocess while the stack's GLM likelihood stage (V1) uses the GPU, so it takes no
# time from the stack. build.py prepends tools/rel_feats.py (dense(), centre()) to this file.
#  1. Test prompt groups: the stack's own groups. infer.py (the stack) builds them as capped_agglo(E @ E.T, 18, 0.70) on the
#     Qwen embeddings it saves to /kaggle/temp/qgroups/group_emb.npy; we redo exactly that on the same file. If the file
#     is missing or bad, the capped TF-IDF agglomeration of our ntl0-rel (min_df 2, max_df 0.05, threshold 0.02).
#  2. H = log-proba of LR(C=0.1, balanced) on StandardScaler(64 style features minus the true-prompt mean), fit on
#     train.csv only; applied to the test features minus the mean of their recovered group (as ntl0-rel, LB 0.451 vs 0.424).
# Output: one npz (ids, labels, H, G, src), written to a temp name and renamed, so a half-written file is never read.
import argparse, os, time


def capped_agglo(S, cap=18, thr=0.02):
    n = len(S); A = S.astype(np.float32).copy(); np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32); alive = np.ones(n, bool); lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf); k = int(np.argmax(M)); i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr: break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new; A[:, i] = new; A[i, i] = -np.inf; A[j] = -np.inf; A[:, j] = -np.inf
        size[i] += size[j]; alive[j] = False; lab[lab == j] = i
    return lab


def rel_groups(texts, emb_path, group_sim=0.70, tfidf_thr=0.02):
    """-> (groups, source). The stack's Qwen groups when its embedding file is usable, else ntl0's TF-IDF groups."""
    if len(texts) < 2:
        return np.zeros(len(texts), int), "single"
    if emb_path and os.path.isfile(emb_path):
        try:
            E = np.load(emb_path).astype(np.float32)
            assert E.ndim == 2 and E.shape[0] == len(texts) and np.isfinite(E).all()
            G = capped_agglo(E @ E.T, 18, group_sim)
            assert np.bincount(G).max() <= 18
            return G, "stack-qwen"
        except Exception as e:
            print("rel: stack groups unusable, TF-IDF groups instead:", repr(e), flush=True)
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        Xc = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(texts)
        return capped_agglo((Xc @ Xc.T).toarray(), 18, tfidf_thr), "ntl0-tfidf"
    except ValueError as e:   # tiny or empty vocabulary (the visible sample): every passage is its own group
        print("rel: TF-IDF groups failed, singletons:", repr(e), flush=True)
        return np.arange(len(texts)), "singletons"


def main():
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    p = argparse.ArgumentParser()
    p.add_argument("--train"); p.add_argument("--test"); p.add_argument("--emb", default=""); p.add_argument("--out")
    a = p.parse_args(); t0 = time.time()
    tr = pd.read_csv(a.train); te = pd.read_csv(a.test, dtype={"id": str})
    trt = tr.text.fillna("").astype(str).values; tet = te.text.fillna("").astype(str).values
    labels = np.array(sorted(tr.model.unique())); y = np.searchsorted(labels, tr.model.values)
    Dtr = centre(dense(trt), tr.prompt_id.values)
    sc = StandardScaler().fit(Dtr)
    m = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(Dtr), y)
    assert (m.classes_ == np.arange(len(labels))).all()
    Dte = dense(tet)
    print(f"rel: head fit, test features {Dte.shape} ({time.time() - t0:.0f}s)", flush=True)
    G, src = rel_groups(tet, a.emb)
    sz = np.bincount(np.unique(G, return_inverse=True)[1])
    print(f"rel: groups from {src}: {len(sz)} groups, size histogram {np.bincount(sz).tolist()} ({time.time() - t0:.0f}s)", flush=True)
    H = m.predict_log_proba(sc.transform(centre(Dte, G)))
    assert H.shape == (len(te), len(labels)) and np.isfinite(H).all()
    tmp = a.out + ".part.npz"
    np.savez(tmp, ids=te.id.astype(str).values.astype("U"), labels=labels.astype("U"), H=H, G=np.asarray(G), src=np.array(src))
    os.replace(tmp, a.out)
    print(f"rel: wrote {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
