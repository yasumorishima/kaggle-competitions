# Per-prompt assignment (kernels/ntl1/ours_assign.py) on a real out-of-fold reader (kernels/tpu_oof output).
# usage: python3 -I assign_oof.py <train.csv> <oof dir> <ntl1 dir>
# Paired by row: argmax vs assignment at beta 0/0.25/0.5/1, groups = true prompts or capped TF-IDF clusters (cap 18,
# as in beta_sim.py), all rows or 70% of rows kept. 95% intervals: bootstrap over prompts (2000 draws).
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[3])
from ours_assign import ours_assign
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score
tr = pd.read_csv(sys.argv[1]); D = sys.argv[2]
ids = pd.read_csv(f"{D}/oof_ids.csv"); meta = json.load(open(f"{D}/oof_meta.json"))
assert (ids.id.values == tr.id.values).all(), "row order differs"
cls = np.array(meta["classes"]); y = np.searchsorted(cls, tr.model.values); L = np.load(f"{D}/oof_logp.npy").astype(np.float64)
assert L.shape == (len(tr), 18) and np.isfinite(L).all()
print("reader:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in meta.items() if k != "classes"})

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
gt = pd.factorize(tr.prompt_id)[0]
Xc = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(tr.text.values)
Gc = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.02)
print("capped tf-idf groups: ARI", round(adjusted_rand_score(gt, Gc), 3), "groups", len(np.unique(Gc)))

def ba_w(correct, yy, w):
    num = np.bincount(yy, weights=w * correct, minlength=18); den = np.bincount(yy, weights=w, minlength=18)
    return np.mean(num[den > 0] / den[den > 0])
rng = np.random.default_rng(0); B = 2000; cur0 = L.argmax(1)
rows = []
for gname, G in (("true prompts", gt), ("capped tf-idf", Gc)):
    for keep in (1.0, 0.7):
        reps = 1 if keep == 1.0 else 5
        acc = {}
        for rep in range(reps):
            m = np.ones(len(tr), bool) if keep == 1.0 else rng.random(len(tr)) < keep
            idx = np.nonzero(m)[0]; yy = y[idx]; pp = gt[idx]
            preds = {"argmax": cur0[idx]}
            for beta in (0.0, 0.25, 0.5, 1.0):
                preds[f"b{beta}"] = ours_assign(L[idx], cur0[idx], G[idx], beta=beta)[0]
            up, inv = np.unique(pp, return_inverse=True)
            W = np.stack([np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[inv] for _ in range(B)])
            c0 = (preds["argmax"] == yy).astype(float); c5 = (preds["b0.5"] == yy).astype(float); one = np.ones(len(idx))
            b0 = np.array([ba_w(c0, yy, w) for w in W]); b5 = np.array([ba_w(c5, yy, w) for w in W])
            for k, p in preds.items():
                c = (p == yy).astype(float); bk = np.array([ba_w(c, yy, w) for w in W])
                acc.setdefault(k, []).append((ba_w(c, yy, one), ba_w(c, yy, one) - ba_w(c0, yy, one), *np.percentile(bk - b0, [2.5, 97.5]),
                                              ba_w(c, yy, one) - ba_w(c5, yy, one), *np.percentile(bk - b5, [2.5, 97.5])))
        for k, v in acc.items():
            v = np.mean(v, 0); rows.append((gname, keep, k, *v))
R = pd.DataFrame(rows, columns=["groups", "keep", "version", "BA", "d_argmax", "lo95", "hi95", "d_b0.5", "lo95_", "hi95_"])
pd.set_option("display.width", 200); print(R.round(4).to_string(index=False))
# per class recall, true prompts, all rows: argmax vs beta 0.5
new = ours_assign(L, cur0, gt, beta=0.5)[0]
pc = pd.DataFrame({"model": cls, "argmax": [np.mean(cur0[y == c] == c) for c in range(18)], "b0.5": [np.mean(new[y == c] == c) for c in range(18)]})
pc["diff"] = pc["b0.5"] - pc["argmax"]; print(pc.round(3).to_string(index=False))
