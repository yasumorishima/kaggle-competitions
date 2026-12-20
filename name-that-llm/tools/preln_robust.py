# Robustness of prel + prel-ngram (kaggle-notes #26, 12-12) to imperfect prompt groups at test time.
# The two pool readers score group-centred features; on test the groups are recovered (capped agglomeration) and the
# hidden test is NOT 18 models per prompt (ntl0-assign lost 0.058 on LB). Here the train rows are re-grouped:
#   true      true prompts (as in preln_oof.py; checks the raw/centring identity against the saved scores)
#   drop30/50 30 % / 50 % of the rows of every prompt removed (groups miss models), scored on the kept rows
#   merge2    two prompts merged into one group (every model twice)
#   recovered capped agglomeration on content-word TF-IDF (the kernel's grouping), all rows
#   dup       drop 40 % then duplicate-model groups: merge each drop40 prompt with another drop40 prompt
# Gains are paired against p18famev on the same rows (the rel head H is refit on the same grouping); prompt bootstrap.
#   python3 -I preln_robust.py TRAIN_CSV OOF_DIR POOL_V19 EVIDENCE_NPZ OUT_JSON
import sys, json, os, time, importlib.util
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
TRAIN, OD, POOL, EV, OUT = sys.argv[1:6]
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
here = os.path.dirname(os.path.abspath(__file__))
def mod(n, p, extra=None):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    if extra: m.__dict__.update(extra)
    s.loader.exec_module(m); return m
RF = mod("rf", f"{here}/rel_feats.py"); FE = mod("fe", f"{here}/../kernels/ntl6/ours_famev.py")
PR = mod("pr", f"{here}/../kernels/ntl7/ours_prel.py", {"dense": RF.dense, "centre": RF.centre})
tr = pd.read_csv(TRAIN); ids = pd.read_csv(f"{OD}/oof_ids.csv"); assert (ids.id.values == tr.id.values).all()
cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"]); K = len(cls)
y = np.searchsorted(cls, tr.model.values); g = tr.prompt_id.values; fold = ids.fold.values
L0 = np.load(f"{OD}/oof_logp.npy").astype(float)
E = np.load(EV); P18 = E["P18"]; Ffam = {k: E[f"F_{k}"] for k in FE.FAMILIES}
pool = PR.load_pool_groups(POOL)
dS, cS = PR.style_readers(pool, tr.text.values, None, cls, log=log, raw=True)[1]
dN, cN = PR.prel_ngram_reader(pool, tr.text.values, None, cls, log=log, raw=True)
np.savez(OUT.replace(".json", "_raw.npz"), dS=dS, cS=cS, dN=dN, cN=cN)
D = RF.dense(tr.text.values)
def ba(p, idx):
    return float(np.mean([np.mean(p[idx][y[idx] == k] == k) for k in range(K) if (y[idx] == k).any()]))
def boot(pn, pb, idx, B=1000):
    gi = g[idx]; uo = np.unique(gi); rows = {k: idx[gi == k] for k in uo}; r = np.random.RandomState(0); bs = []
    for _ in range(B):
        s = np.concatenate([rows[k] for k in r.choice(uo, len(uo))]); bs.append(ba(pn, s) - ba(pb, s))
    return np.percentile(bs, [2.5, 97.5]).round(4).tolist()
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
def run(keep, G, name, ws=((1.0, 0.5), (0.75, 0.5))):
    """keep: row mask; G: grouping of the kept rows (array aligned to all rows, only kept used)."""
    idx = np.where(keep)[0]; Gk = G[idx]
    # rel head H refit per fold on the true train prompts (fit side), applied with the grouping G (score side), as in the kernel
    H = np.zeros((len(idx), K)); Dg = RF.centre(D[idx], Gk); Dt = RF.centre(D, g)
    for k in range(5):
        o = fold != k; sc = StandardScaler().fit(Dt[o])
        m = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(Dt[o]), y[o])
        f = fold[idx] == k; H[f] = m.predict_log_proba(sc.transform(Dg[f]))
    PRl = PR._zs(RF.centre(dS[idx], Gk) + cS); NG = PR._zs(RF.centre(dN[idx], Gk) + cN)
    base = L0[idx] + 0.25 * H + 0.35 * P18[idx]; Fk = {k: v[idx] for k, v in Ffam.items()}
    pb = np.full(len(y), -1); pb[idx] = FE.apply_famev(base, Fk, list(cls), 0.5, 0.4)[0].argmax(1)
    out = {"rows": int(len(idx)), "p18famev": round(ba(pb, idx), 4)}
    for a, b in ws:
        pn = np.full(len(y), -1); pn[idx] = FE.apply_famev(base + a * NG + b * PRl, Fk, list(cls), 0.5, 0.4)[0].argmax(1)
        out[f"ng{a}_prel{b}"] = dict(gain=round(ba(pn, idx) - ba(pb, idx), 4), ci=boot(pn, pb, idx))
    log(name, json.dumps(out)); return out
rs = np.random.RandomState(11); res = {}
allr = np.ones(len(y), bool)
res["true"] = run(allr, g, "true")
for fr in (0.3, 0.5):
    keep = rs.rand(len(y)) >= fr; res[f"drop{int(fr * 100)}"] = run(keep, g, f"drop{int(fr * 100)}")
up = np.unique(g); perm = rs.permutation(up); mp = {p: perm[i // 2 * 2] for i, p in enumerate(perm)}
gm = np.array([mp[p] for p in g]); res["merge2"] = run(allr, gm, "merge2")
keep = rs.rand(len(y)) >= 0.4; res["drop40_merge2"] = run(keep, gm, "drop40_merge2")
Xc = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(tr.text.values)
Gr = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.02); res["recovered"] = run(allr, Gr, "recovered")
json.dump(res, open(OUT, "w"), indent=1); log("done")
