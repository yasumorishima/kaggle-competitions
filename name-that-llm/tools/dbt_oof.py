# ntl8: the own DeBERTa-v3 reader (fit on the Open Pool v19 only, kernels/ntl8/dbt_train.py, output of the TPU session
# yasunorim/ntl-dbt-train) added to ntl6-p18famev on the prompt-grouped OOF (kaggle-notes #26, 12-12).
# The reader never saw train.csv, so its train scores are out-of-sample as they stand. It scores rows one by one (no prompt
# grouping), so the small-group / merged-group risk of ntl7-prel does not apply.
# Protocol as preln_oof.py: weight chosen on half of the prompts, confirmed on the other half; full-data best with a prompt
# bootstrap 95% interval; 1,600-row public-LB-like draws (as prel_transfer.py) for the spread one LB pair can show.
#   python3 -I dbt_oof.py TRAIN_CSV OOF_DIR EVIDENCE_NPZ H_NPY DBT_DIR OUT_JSON [W_GRID e.g. 0.5,1,2,3,4,5,6,8]
# OOF_DIR must be the full stack OOF (12-19: the ntl9-qlr kernel's ntl9/ OOF, p18famev 0.510; the ntl6 smoke-run stack gave
# 0.471 and overstated the 1.7B reader's gain, +0.103 vs +0.070 on the real stack; LB showed +0.065).
import sys, json, os, importlib.util
import numpy as np, pandas as pd
TRAIN, OD, EV, HN, DD, OUT = sys.argv[1:7]
here = os.path.dirname(os.path.abspath(__file__))
def mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
FE = mod("fe", f"{here}/../kernels/ntl6/ours_famev.py")
tr = pd.read_csv(TRAIN); ids = pd.read_csv(f"{OD}/oof_ids.csv"); assert (ids.id.values == tr.id.values).all()
cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"]); K = len(cls)
y = np.searchsorted(cls, tr.model.values); g = tr.prompt_id.values; N = len(y)
L0 = np.load(f"{OD}/oof_logp.npy").astype(float); H = np.load(HN).astype(float)
E = np.load(EV); P18 = E["P18"]; Ffam = {k: E[f"F_{k}"] for k in FE.FAMILIES}
di = pd.read_csv(f"{DD}/train_ids.csv"); assert (di.id.values == tr.id.values).all()
rep = json.load(open(f"{DD}/report.json")); assert list(rep["classes"]) == list(cls)
LD = np.load(f"{DD}/train_logits.npy").astype(float); Z = (LD - LD.mean(1, keepdims=True)) / (LD.std(1, keepdims=True) + 1e-9)
fam_of = {c: f for f, cs in FE.FAMILIES.items() for c in cs}; fam_of = {c: fam_of.get(c, c) for c in cls}
def ba(p, idx): return float(np.mean([np.mean(p[idx][y[idx] == k] == k) for k in range(K) if (y[idx] == k).any()]))
def boot(pn, pb, idx, B=1000):
    gi = g[idx]; uo = np.unique(gi); rows = {k: idx[gi == k] for k in uo}; r = np.random.RandomState(0); bs = []
    for _ in range(B):
        s = np.concatenate([rows[k] for k in r.choice(uo, len(uo))]); bs.append(ba(pn, s) - ba(pb, s))
    return np.percentile(bs, [2.5, 97.5]).round(4).tolist()
base = L0 + 0.25 * H + 0.35 * P18
var = lambda w: FE.apply_famev(base + w * Z, Ffam, list(cls), 0.5, 0.4)[0].argmax(1)
allr = np.arange(N); pb = var(0.0)
res = {"reader": {k: rep[k] for k in ("model", "fit_rows", "steps", "hold_bacc", "train_bacc", "minutes") if k in rep},
       "p18famev": round(ba(pb, allr), 4), "dbt_alone": round(ba(Z.argmax(1), allr), 4)}
W = [float(v) for v in sys.argv[7].split(",")] if len(sys.argv) > 7 else [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]; cache = {w: var(w) for w in W}
halves = np.array_split(np.random.RandomState(7).permutation(np.unique(g)), 2)
for h in (0, 1):
    sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
    sc = {w: ba(cache[w], sel) - ba(pb, sel) for w in W}; bw = max(sc, key=sc.get)
    res[f"half{h}"] = dict(chosen=bw, chosen_gain=round(sc[bw], 4), confirm_gain=round(ba(cache[bw], oth) - ba(pb, oth), 4),
                           ci=boot(cache[bw], pb, oth))
full = {w: ba(cache[w], allr) - ba(pb, allr) for w in W}; bw = max(full, key=full.get); pn = cache[bw]
res["all"] = {str(w): round(v, 4) for w, v in full.items()}
res["full_best"] = dict(w=bw, gain=round(full[bw], 4), ci=boot(pn, pb, allr), changed=int((pn != pb).sum()),
                        fixed=int(((pn == y) & (pb != y)).sum()), broken=int(((pn != y) & (pb == y)).sum()))
cross = lambda p: int(sum(1 for a, b in zip(y, p) if a != b and fam_of[cls[a]] != fam_of[cls[b]]))
res["errors"] = {"p18famev": dict(within=int((pb != y).sum()) - cross(pb), cross=cross(pb)),
                 "ntl8": dict(within=int((pn != y).sum()) - cross(pn), cross=cross(pn))}
res["recall"] = {c: [round(float(np.mean(pb[y == k] == k)), 3), round(float(np.mean(pn[y == k] == k)), 3)] for k, c in enumerate(cls)}
rs = np.random.RandomState(5); gs = []
for _ in range(300):
    w_ = rs.dirichlet(np.full(K, 5.0)); pr = w_[y] / np.bincount(y)[y]; idx = rs.choice(N, 1600, p=pr / pr.sum())
    gs.append(ba(pn, idx) - ba(pb, idx))
res["lbdraw_1600_alpha5"] = dict(mean=round(float(np.mean(gs)), 4), sd=round(float(np.std(gs)), 4),
                                 p05_p95=np.percentile(gs, [5, 95]).round(4).tolist())
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
