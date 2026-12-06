# #26 follow-up of part_sim.py (part C): the prompt-relative stylometric head ("rel": 64 dense style features minus the
# mean of the recovered prompt group, LR trained on train folds with true groups). Two questions:
#  1) is it incremental over the public stack's own group centring (twin/cent: reader features minus the group mean)?
#     Stand-in for that: char TF-IDF SVD256, centred in the group, LR (as center_sim.py), added with w 0.35.
#  2) does it survive test groups that are not "one passage per model" (LB: the hidden test repeats a model in a group)?
#     Scenarios as center_sim.py / shift_sim.py: a true prompts, b unequal mix (lognormal 0.5), c 3 prompts merged and cut
#     into chunks of <=18, d c+b. Each head is fit per fold (GroupKFold(5) by prompt, the oof.py folds) and applied to its
#     held rows with the scenario's groups. Paired on the same draw; 95% over draws (prompt bootstrap inside a draw).
# Bases: ours (OOF 0.455), gumbel / temper strengthened to 0.73 (as part_sim.py).
# usage: python3 -I rel_sim.py <train.csv> <oof dir> [draws]
import sys, json, re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import importlib.util, os
spec = importlib.util.spec_from_file_location("ps_dense", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rel_feats.py"))
RF = importlib.util.module_from_spec(spec); spec.loader.exec_module(RF)
tr = pd.read_csv(sys.argv[1]); OD = sys.argv[2]; DRAWS = int(sys.argv[3]) if len(sys.argv) > 3 else 200; K = 18
ids = pd.read_csv(f"{OD}/oof_ids.csv"); L0 = np.load(f"{OD}/oof_logp.npy").astype(float); cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"])
assert (ids.id.values == tr.id.values).all()
y = np.searchsorted(cls, tr.model.values); fold = ids.fold.values; pid = pd.factorize(tr.prompt_id)[0]; NP = pid.max() + 1
rows_of = [np.nonzero(pid == p)[0] for p in range(NP)]
def ba(p, yy): return np.mean([np.mean(p[yy == k] == k) for k in range(K) if (yy == k).any()])
def strong(kind, a, seed=1):
    r = np.random.default_rng(seed); L = L0 + a * np.eye(K)[y]
    return L + r.gumbel(size=L.shape) if kind == "gumbel" else L
bases = {"ours": L0}
for kind in ("gumbel", "temper"):
    lo, hi = 0.0, 20.0
    for _ in range(25):
        m = (lo + hi) / 2; lo, hi = (m, hi) if ba(strong(kind, m).argmax(1), y) < 0.73 else (lo, m)
    bases[kind] = strong(kind, hi)
D = RF.dense(tr.text.values)
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=200000).fit_transform(tr.text)
Z = TruncatedSVD(256, random_state=0).fit_transform(X); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
Dt = RF.centre(D, pid); Zt = RF.centre(Z, pid)
mods = {}
for k in range(5):
    o = fold != k
    sc = StandardScaler().fit(Dt[o]); ms = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(Dt[o]), y[o])
    mc = LogisticRegression(C=10, max_iter=3000).fit(Zt[o], y[o]); mods[k] = (sc, ms, mc)
print("heads fit", flush=True)
def heads(idx, G):
    Dc = RF.centre(D[idx], G); Zc = RF.centre(Z[idx], G); Hs = np.zeros((len(idx), K)); Hc = np.zeros((len(idx), K))
    for k in range(5):
        m = fold[idx] == k
        if m.any(): sc, ms, mc = mods[k]; Hs[m] = ms.predict_log_proba(sc.transform(Dc[m])); Hc[m] = mc.predict_log_proba(Zc[m])
    return Hs, Hc
rng = np.random.default_rng(0); res = {}
WS = (0.1, 0.25, 0.35, 0.5)
for scen in ("a_true", "b_unequal", "c_merge3", "d_merge3_unequal"):
    for _ in range(DRAWS):
        q = np.exp(rng.normal(0, .5 if "unequal" in scen else 0, K)); q /= q.max()
        boot = rng.integers(0, NP, NP); r = 3 if "merge" in scen else 1; idx, G, g = [], [], 0
        for s in range(0, NP, r):
            rr = np.concatenate([rows_of[p] for p in boot[s:s + r]]); rr = rr[rng.random(len(rr)) < q[y[rr]]]; rng.shuffle(rr)
            for c in range(0, len(rr), 18): idx.append(rr[c:c + 18]); G.append(np.full(len(rr[c:c + 18]), g)); g += 1
        idx = np.concatenate(idx); G = np.concatenate(G); yy = y[idx]; Hs, Hc = heads(idx, G)
        for bn, B in bases.items():
            Bi = B[idx]; B1 = Bi + 0.35 * Hc; a0 = ba(Bi.argmax(1), yy); a1 = ba(B1.argmax(1), yy)
            res.setdefault((scen, bn, "centring(stand-in) vs base"), []).append(a1 - a0)
            for w in WS:
                res.setdefault((scen, bn, f"rel w{w} vs base"), []).append(ba((Bi + w * Hs).argmax(1), yy) - a0)
                res.setdefault((scen, bn, f"rel w{w} on top of centring"), []).append(ba((B1 + w * Hs).argmax(1), yy) - a1)
    print("scenario", scen, "done", flush=True)
for key, v in res.items():
    v = np.array(v); print(f"{key[0]:18s} {key[1]:7s} {key[2]:30s} {v.mean():+.4f} [{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]")
