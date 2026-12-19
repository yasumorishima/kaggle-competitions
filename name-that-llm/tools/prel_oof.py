# Pool style readers on top of ntl6-p18famev (kaggle-notes #26, 12-12): does a reader of style features (sty) or of
# prompt-relative style features (prel), both learned on the Open Pool v19 (data only), add to our best own system?
# Same scoring as own_famev_oof.py: train.csv, oof.py prompt folds, pool rows on/near train prompts or passages dropped
# (so the pool readers never saw train rows). Parts are added before the famev gate:
#   S = famev(L0 + 0.25 H + 0.35 P18 + w * R, lam 0.5, gap 0.4)
# w chosen on half of the prompts, confirmed on the other half (and swapped); prompt-bootstrap 95 %; paired vs p18famev.
#   python3 -I prel_oof.py TRAIN_CSV OOF_DIR POOL_V19 EVIDENCE_NPZ H_NPY OUT_DIR
import sys, json, os, time, importlib.util, itertools
import numpy as np, pandas as pd
TRAIN, OD, POOL, EV, HN, OUT = sys.argv[1:7]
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
y = np.searchsorted(cls, tr.model.values); g = tr.prompt_id.values
L0 = np.load(f"{OD}/oof_logp.npy").astype(float); H = np.load(HN).astype(float)
E = np.load(EV); P18 = E["P18"]; Ffam = {k: E[f"F_{k}"] for k in FE.FAMILIES}
def ba(p, idx=None):
    yy, pp = (y, p) if idx is None else (y[idx], p[idx])
    return float(np.mean([np.mean(pp[yy == k] == k) for k in range(K) if (yy == k).any()]))
base_pre = L0 + 0.25 * H + 0.35 * P18
pb = FE.apply_famev(base_pre, Ffam, list(cls), 0.5, 0.4)[0].argmax(1); log("p18famev OOF", round(ba(pb), 4))
pool = PR.load_pool_groups(POOL); log("pool rows", len(pool))
STY, PREL = PR.style_readers(pool, tr.text.values, g, cls, log=log)
np.savez(f"{OUT}/style_evidence.npz", STY=STY, PREL=PREL)
res = {"p18famev": round(ba(pb), 4), "sty_alone": round(ba(STY.argmax(1)), 4), "prel_alone": round(ba(PREL.argmax(1)), 4)}
log(res)
ug = np.unique(g); halves = np.array_split(np.random.RandomState(7).permutation(ug), 2)
def boot(pn, pb, idx, B=1000):
    gi = g[idx]; uo = np.unique(gi); rows = {k: idx[gi == k] for k in uo}; r = np.random.RandomState(0); bs = []
    for _ in range(B):
        s = np.concatenate([rows[k] for k in r.choice(uo, len(uo))]); bs.append(ba(pn, s) - ba(pb, s))
    return np.percentile(bs, [2.5, 97.5]).round(4).tolist()
W = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
grids = {"sty": [(w, 0) for w in W], "prel": [(0, w) for w in W], "sty+prel": list(itertools.product([0.2, 0.35, 0.5], [0.2, 0.35, 0.5, 0.75]))}
def variant(a, b): return FE.apply_famev(base_pre + a * STY + b * PREL, Ffam, list(cls), 0.5, 0.4)[0].argmax(1)
for part, grid in grids.items():
    cache = {p: variant(*p) for p in grid}; r = {}
    for h in (0, 1):
        sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
        sc = {p: ba(cache[p], sel) - ba(pb, sel) for p in grid}; best = max(sc, key=sc.get); pn = cache[best]
        r[f"half{h}"] = dict(chosen=best, chosen_gain=round(sc[best], 4), confirm_gain=round(ba(pn, oth) - ba(pb, oth), 4), ci=boot(pn, pb, oth))
    full = {p: ba(cache[p]) - ba(pb) for p in grid}; bf = max(full, key=full.get); pn = cache[bf]
    r["full_best"] = dict(setting=bf, gain=round(full[bf], 4), ci=boot(pn, pb, np.arange(len(y))),
                          fixed=int(((pn == y) & (pb != y)).sum()), broken=int(((pn != y) & (pb == y)).sum()))
    r["all"] = {str(p): round(v, 4) for p, v in full.items()}; r["tried"] = len(grid); res[part] = r
    log(part, json.dumps(r))
json.dump(res, open(f"{OUT}/prel_oof.json", "w"), indent=1); log("done")
