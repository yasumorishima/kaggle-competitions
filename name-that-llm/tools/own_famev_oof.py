# own-famev on our own stack (kaggle-notes #26, 12-10): does within-family evidence learned from the Open Pool v19
# (data only: text + model label; no one else's code) lift our TF-IDF stack (ntl0, OOF 0.455) and ntl0-rel?
# Scored on train.csv with the oof.py prompt folds. The pool readers never saw train rows: pool rows that regenerate a
# train prompt, sit near a train prompt or near a train passage (pool's own flags / cosines) are dropped, so the pool
# side is held out for every train row (no fold refit needed).
# Bases (18 log-prob columns per train row, prompt-grouped OOF):
#   stack      ntl0 level-2 LR (oof_logp.npy)                                     = ntl0-argmax (LB 0.424)
#   rel        stack + 0.25 * prompt-relative style head (fit per fold, true prompts) = ntl0-rel  (LB 0.451)
# Parts:
#   famev      for a row whose top answer is in claude / gpt / gemini / glm and whose within-family top-two gap (softmax
#              inside the family) is below gap, add lam * z(pool within-family LinearSVC) to that family's columns
#   pool18     + w * z(pool 18-class LinearSVC) to every row (a second reader trained on the pool), then famev
# lam / gap / w chosen on half of the prompts, confirmed on the other half (and swapped); prompt-bootstrap 95 %.
#   python3 -I own_famev_oof.py TRAIN_CSV OOF_DIR POOL_V19_PARQUET OUT_DIR
import sys, json, time, itertools, importlib.util, os
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

TRAIN, OD, POOL, OUT = sys.argv[1:5]
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
spec = importlib.util.spec_from_file_location("rf", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rel_feats.py"))
RF = importlib.util.module_from_spec(spec); spec.loader.exec_module(RF)
spec = importlib.util.spec_from_file_location("fe", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels", "ntl6", "ours_famev.py"))
FE = importlib.util.module_from_spec(spec); spec.loader.exec_module(FE)

tr = pd.read_csv(TRAIN); ids = pd.read_csv(f"{OD}/oof_ids.csv"); assert (ids.id.values == tr.id.values).all()
cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"]); K = len(cls)
y = np.searchsorted(cls, tr.model.values); fold = ids.fold.values; g = tr.prompt_id.values
L0 = np.load(f"{OD}/oof_logp.npy").astype(float)

def ba(p, idx=None):
    yy, pp = (y, p) if idx is None else (y[idx], p[idx])
    return float(np.mean([np.mean(pp[yy == k] == k) for k in range(K) if (yy == k).any()]))

# rel head OOF (as ntl0-rel: LR C 0.1 on centred dense style features, w 0.25; true prompt groups on both sides)
D = RF.dense(tr.text.values); Dc = RF.centre(D, g); H = np.zeros_like(L0)
for k in range(5):
    o = fold != k; sc = StandardScaler().fit(Dc[o])
    m = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(Dc[o]), y[o])
    H[~o] = m.predict_log_proba(sc.transform(Dc[~o]))
bases = {"stack": L0, "rel": L0 + 0.25 * H}
log("bases", {k: round(ba(v.argmax(1)), 4) for k, v in bases.items()})

pool = FE.load_pool_v19(POOL, verify=False)
log("pool v19 rows after the train-distance filter", len(pool), pool.model.value_counts().to_dict())
Ffam, P18 = FE.pool_readers(pool, tr.text.values, list(cls), log=log)
np.savez(f"{OUT}/own_famev_evidence.npz", P18=P18, **{f"F_{k}": v for k, v in Ffam.items()})
log("pool 18-class reader alone", round(ba(P18.argmax(1)), 4))

def variant(S, lam, gap, w):
    S = S + w * P18 if w else S
    return FE.apply_famev(S, Ffam, list(cls), lam, gap)[0] if lam else S

ug = np.unique(g); halves = np.array_split(np.random.RandomState(7).permutation(ug), 2)
def boot(pn, pb, idx, B=1000):
    gi = g[idx]; uo = np.unique(gi); rows = {k: idx[gi == k] for k in uo}; r = np.random.RandomState(0); bs = []
    for _ in range(B):
        s = np.concatenate([rows[k] for k in r.choice(uo, len(uo))]); bs.append(ba(pn, s) - ba(pb, s))
    return np.percentile(bs, [2.5, 97.5]).round(4).tolist()

grids = {"famev": [(l, gp, 0.0) for l, gp in itertools.product([0.25, 0.5, 1.0, 2.0, 4.0], [0.2, 0.4, 0.65, 1.01])],
         "pool18": [(0.0, 1.01, w) for w in [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]],
         "pool18+famev": [(l, gp, w) for l, gp, w in itertools.product([0.5, 1.0, 2.0], [0.4, 1.01], [0.2, 0.35, 0.5, 0.75])]}
res = {"bases": {k: round(ba(v.argmax(1)), 4) for k, v in bases.items()}, "pool18_alone": round(ba(P18.argmax(1)), 4)}
for bn, S in bases.items():
    pb = S.argmax(1)
    for part, grid in grids.items():
        r = {}
        for h in (0, 1):
            sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
            sc = {p: ba(variant(S, *p).argmax(1), sel) - ba(pb, sel) for p in grid}
            best = max(sc, key=sc.get); pn = variant(S, *best).argmax(1)
            r[f"half{h}"] = dict(chosen=best, chosen_gain=round(sc[best], 4), confirm_gain=round(ba(pn, oth) - ba(pb, oth), 4),
                                 ci=boot(pn, pb, oth), changed=int((pn != pb).sum()))
        # one setting for the kernel: best mean over the two halves' confirm sides is the same as best on all rows; report it
        full = {p: ba(variant(S, *p).argmax(1)) - ba(pb) for p in grid}; bf = max(full, key=full.get); pn = variant(S, *bf).argmax(1)
        r["full_best"] = dict(setting=bf, gain=round(full[bf], 4), ci=boot(pn, pb, np.arange(len(y))),
                              fixed=int(((pn == y) & (pb != y)).sum()), broken=int(((pn != y) & (pb == y)).sum()),
                              per_class={cls[k]: [round(float(np.mean(pb[y == k] == k)), 3), round(float(np.mean(pn[y == k] == k)), 3)] for k in range(K)})
        r["tried"] = len(grid); res[f"{bn}/{part}"] = r; log(bn, part, json.dumps({k: v for k, v in r.items() if k != "full_best"}), "full", r["full_best"]["setting"], r["full_best"]["gain"], r["full_best"]["ci"])
json.dump(res, open(f"{OUT}/own_famev_oof.json", "w"), indent=1)
log("done")
