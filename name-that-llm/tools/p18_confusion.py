# Confusion of ntl6-p18famev (LB 0.473) on the prompt-grouped OOF (kaggle-notes #26, 12-12).
# Rebuilds the p18famev scores from the saved pieces: ntl0 stack OOF (oof_logp.npy) + 0.25 * rel head (refit per fold,
# true prompts) + 0.35 * pool 18-class reader + own-famev (lam 0.5, gap 0.4) with the pool evidence saved by own_famev_oof.py.
#   python3 -I p18_confusion.py TRAIN_CSV OOF_DIR EVIDENCE_NPZ OUT_JSON
import sys, json, os, importlib.util
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
TRAIN, OD, EV, OUT = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
def mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RF = mod("rf", f"{here}/rel_feats.py"); FE = mod("fe", f"{here}/../kernels/ntl6/ours_famev.py")
tr = pd.read_csv(TRAIN); ids = pd.read_csv(f"{OD}/oof_ids.csv"); assert (ids.id.values == tr.id.values).all()
cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"]); K = len(cls)
y = np.searchsorted(cls, tr.model.values); fold = ids.fold.values; g = tr.prompt_id.values
L0 = np.load(f"{OD}/oof_logp.npy").astype(float)
D = RF.dense(tr.text.values); Dc = RF.centre(D, g); H = np.zeros_like(L0)
for k in range(5):
    o = fold != k; sc = StandardScaler().fit(Dc[o])
    m = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(Dc[o]), y[o])
    H[~o] = m.predict_log_proba(sc.transform(Dc[~o]))
E = np.load(EV); P18 = E["P18"]; Ffam = {k: E[f"F_{k}"] for k in FE.FAMILIES}
S = FE.apply_famev(L0 + 0.25 * H + 0.35 * P18, Ffam, list(cls), 0.5, 0.4)[0]; p = S.argmax(1)
ba = float(np.mean([np.mean(p[y == k] == k) for k in range(K)]))
fam_of = {m: f for f, ms in FE.FAMILIES.items() for m in ms}; fam = np.array([fam_of.get(c, c) for c in cls])
C = np.zeros((K, K), int); np.add.at(C, (y, p), 1)
err = int((p != y).sum()); within = int(((p != y) & (fam[p] == fam[y])).sum())
famC = pd.crosstab(pd.Series(fam[y], name="true"), pd.Series(fam[p], name="pred"))
pairs = sorted([(int(C[i, j]), cls[i], cls[j]) for i in range(K) for j in range(K) if i != j], reverse=True)[:25]
famacc = {f: float(np.mean(fam[p][fam[y] == f] == f)) for f in np.unique(fam)}
res = dict(balanced_acc=round(ba, 4), errors=err, within_family_errors=within, cross_family_errors=err - within,
           recall={cls[k]: round(float(C[k, k] / C[k].sum()), 3) for k in range(K)},
           family_recall=famacc, family_confusion=famC.to_dict(), top_pairs=pairs, matrix=C.tolist(), classes=cls.tolist())
json.dump(res, open(OUT, "w"), indent=1)
np.save(OUT.replace(".json", "_S.npy"), S.astype(np.float32)); np.save(OUT.replace(".json", "_H.npy"), H.astype(np.float32))
print("balanced acc", round(ba, 4), "errors", err, "within-family", within, "cross", err - within)
print("family recall", {k: round(v, 3) for k, v in famacc.items()}); print(famC)
for k in range(K): print(f"{cls[k]:24s} recall {C[k, k] / C[k].sum():.3f}  top wrong: " + ", ".join(f"{cls[j]}:{C[k, j]}" for j in np.argsort(-C[k])[:4] if j != k))
print("top pairs (true -> pred):"); [print(" ", c, a, "->", b) for c, a, b in pairs]
