# Learned stacking of our readers (kaggle-notes #26, 12-12): replace the hand rule of ntl6-p18famev
#   famev(L0 + 0.25 H + 0.35 P18, lam 0.5, gap 0.4)
# by a multinomial LR (balanced) on all reader scores, cross-fitted on the same prompt folds (level-1 scores are already OOF):
#   inputs  z(L1 svc, lr, nb)  H (rel head)  P18 (pool 18-class)  F (pool within-family, 16 cols)  F x [top in family]
#           [+ STY, PREL pool style readers, if given]
# C chosen on half of the prompts (rows are OOF for every C), confirmed on the other half (and swapped); prompt bootstrap.
#   python3 -I meta_oof.py TRAIN_CSV OOF_DIR EVIDENCE_NPZ H_NPY STYLE_NPZ|- OUT_JSON
import sys, json, os, importlib.util
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
TRAIN, OD, EV, HN, STN, OUT = sys.argv[1:7]
here = os.path.dirname(os.path.abspath(__file__))
s_ = importlib.util.spec_from_file_location("fe", f"{here}/../kernels/ntl6/ours_famev.py"); FE = importlib.util.module_from_spec(s_); s_.loader.exec_module(FE)
tr = pd.read_csv(TRAIN); ids = pd.read_csv(f"{OD}/oof_ids.csv"); assert (ids.id.values == tr.id.values).all()
cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"]); K = len(cls)
y = np.searchsorted(cls, tr.model.values); g = tr.prompt_id.values; fold = ids.fold.values
L0 = np.load(f"{OD}/oof_logp.npy").astype(float); H = np.load(HN).astype(float)
L1 = [np.load(f"{OD}/oof_l1_{n}.npy").astype(float) for n in ("svc", "lr", "nb")]
E = np.load(EV); P18 = E["P18"]; Ffam = {k: E[f"F_{k}"] for k in FE.FAMILIES}
def ba(p, idx=None):
    yy, pp = (y, p) if idx is None else (y[idx], p[idx])
    return float(np.mean([np.mean(pp[yy == k] == k) for k in range(K) if (yy == k).any()]))
pre = L0 + 0.25 * H + 0.35 * P18; pb = FE.apply_famev(pre, Ffam, list(cls), 0.5, 0.4)[0].argmax(1)

def meta_feats(L1, H, P18, Ffam, top, extra=()):
    F = np.zeros((len(H), K)); Fg = np.zeros((len(H), K))
    for k, labs in FE.FAMILIES.items():
        cols = [list(cls).index(l) for l in sorted(labs)]; F[:, cols] = Ffam[k]
        Fg[:, cols] = Ffam[k] * np.isin(top, cols)[:, None]
    return np.hstack(list(L1) + [H, P18, F, Fg] + list(extra))
extra = []
if STN != "-":
    St = np.load(STN); extra = [St["STY"], St["PREL"]]
sets = {"meta": meta_feats(L1, H, P18, Ffam, pre.argmax(1))}
if extra: sets["meta+style"] = meta_feats(L1, H, P18, Ffam, pre.argmax(1), extra)
Cs = [0.003, 0.01, 0.03, 0.1, 0.3]
ug = np.unique(g); halves = np.array_split(np.random.RandomState(7).permutation(ug), 2)
def boot(pn, pb, idx, B=1000):
    gi = g[idx]; uo = np.unique(gi); rows = {k: idx[gi == k] for k in uo}; r = np.random.RandomState(0); bs = []
    for _ in range(B):
        s = np.concatenate([rows[k] for k in r.choice(uo, len(uo))]); bs.append(ba(pn, s) - ba(pb, s))
    return np.percentile(bs, [2.5, 97.5]).round(4).tolist()
res = {"p18famev": round(ba(pb), 4)}
for name, X in sets.items():
    P = {}
    for C in Cs:
        o = np.zeros((len(y), K))
        for k in range(5):
            a = fold != k; sc = StandardScaler().fit(X[a])
            m = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(sc.transform(X[a]), y[a])
            o[~a] = m.predict_log_proba(sc.transform(X[~a]))
        P[C] = o.argmax(1)
    r = {"per_C": {str(C): round(ba(P[C]), 4) for C in Cs}}
    for h in (0, 1):
        sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
        best = max(Cs, key=lambda C: ba(P[C], sel)); pn = P[best]
        r[f"half{h}"] = dict(chosen=best, chosen_gain=round(ba(pn, sel) - ba(pb, sel), 4), confirm_gain=round(ba(pn, oth) - ba(pb, oth), 4), ci=boot(pn, pb, oth))
    bf = max(Cs, key=lambda C: ba(P[C])); pn = P[bf]
    r["full_best"] = dict(C=bf, score=round(ba(pn), 4), gain=round(ba(pn) - ba(pb), 4), ci=boot(pn, pb, np.arange(len(y))),
                          fixed=int(((pn == y) & (pb != y)).sum()), broken=int(((pn != y) & (pb == y)).sum()),
                          within_family_errors=None)
    res[name] = r; print(name, json.dumps(r), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
