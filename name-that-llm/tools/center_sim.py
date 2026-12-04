# Does "group centering" (the 0.730 stack's twin / cent terms: features minus the mean of the recovered prompt group) keep
# its train-CV gain when a test group is not "one passage per model"? Own TF-IDF char reader (SVD 256 + LR), GroupKFold(5)
# by prompt. Test groups of the held-out fold: (a) true prompts, (b) unequal mix (lognormal sigma 0.5 keep rates),
# (c) 3 prompts merged and cut into chunks of <=18 (a model repeats inside a group: the LB-matching case of shift_sim.py),
# (d) (c) + unequal. Paired against the plain reader on the same rows; 200 draws (scenario + prompt bootstrap).
# usage: python3 -I center_sim.py <train.csv>
import sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
tr = pd.read_csv(sys.argv[1]); K = 18
cls = np.array(sorted(tr.model.unique())); y = np.searchsorted(cls, tr.model.values); pid = pd.factorize(tr.prompt_id)[0]
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=200000).fit_transform(tr.text)
Z = TruncatedSVD(256, random_state=0).fit_transform(X); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
def center(Z, G):
    out = Z.copy()
    for g in np.unique(G):
        ii = G == g
        if ii.sum() >= 2: out[ii] -= Z[ii].mean(0)
    return out
def ba(pred, yy): return np.mean([np.mean(pred[yy == k] == k) for k in range(K) if (yy == k).any()])
rng = np.random.default_rng(0)
res = {}
for k, (a, b) in enumerate(GroupKFold(5).split(Z, y, pid)):
    Zc = center(Z, pid)
    lp = LogisticRegression(C=10, max_iter=3000).fit(Z[a], y[a]); lc = LogisticRegression(C=10, max_iter=3000).fit(Zc[a], y[a])
    pb = np.unique(pid[b]); rows_of = {p: b[pid[b] == p] for p in pb}
    for scen in ("a_true", "b_unequal", "c_merge3", "d_merge3_unequal"):
        for _ in range(40):
            q = np.exp(rng.normal(0, .5 if "unequal" in scen else 0, K)); q /= q.max()
            boot = rng.choice(pb, len(pb)); r = 3 if "merge" in scen else 1
            idx, G, g = [], [], 0
            for s in range(0, len(boot), r):
                rr = np.concatenate([rows_of[p] for p in boot[s:s + r]]); rr = rr[rng.random(len(rr)) < q[y[rr]]]; rng.shuffle(rr)
                for c in range(0, len(rr), 18): idx.append(rr[c:c + 18]); G.append(np.full(len(rr[c:c + 18]), g)); g += 1
            idx = np.concatenate(idx); G = np.concatenate(G); yy = y[idx]
            Lp = lp.predict_log_proba(Z[idx]); Lc = lc.predict_log_proba(center(Z[idx], G))
            a0 = ba(Lp.argmax(1), yy)
            for name, L in (("centered only", Lc), ("plain + 0.35 centered", Lp + .35 * Lc), ("plain + 1.0 centered", Lp + Lc)):
                res.setdefault((scen, name), []).append(ba(L.argmax(1), yy) - a0)
            res.setdefault((scen, "plain BA"), []).append(a0)
    print("fold", k, flush=True)
for (s, n), v in sorted(res.items()):
    v = np.array(v); print(f"{s:18s} {n:24s} {v.mean():+.4f} [{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]")
