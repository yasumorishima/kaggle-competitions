"""Train the own b5r re-ranker (LightGBM lambdarank) on the dumped held-out rows and check it on the np-examples sets.

    python enveda-casmi26/kernels/b5r/train_ranker.py DUMP_DIR OUT_MODEL [mode=slot|gate]

DUMP_DIR holds train/b5r_feats_train*.parquet (class-2 simulations, several seeds are merged, duplicate structures
dropped) and c4/, c1np/, c1o/ b5r_feats_<set>.parquet (enveda-np-examples, never used for fitting or choosing),
written by b5r_dump.py (build_dump.py). Settings are chosen by 5-fold grouped CV on the train rows only.

mode=slot (default): the ranker re-orders only the candidates WITHOUT library spectra (and not gated) among the list
  positions those candidates hold in b5's order; candidates with spectra keep their positions. It is trained on the
  no-spectra rows only. A class-1 truth (it has spectra) cannot move, so the LB-sensitive library handling of b5
  (gate 0.8, x0.7 below 0.5, partial matches 0.5-0.8 left alone) is untouched by construction.
mode=gate: the ranker re-orders every candidate of molecules whose best library match is below the gate (b5's tp rule
  applied on top). Kept for the record: on c1o it can demote class-1 truths with partial matches.
"""
import glob
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ours_rankfeat import MODEL_FEATS, final_score  # noqa: E402

D, OUT = sys.argv[1], sys.argv[2]
kv = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
MODE = kv.get("mode", "slot")
GATE = 0.8
tr = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(D, "train", "b5r_feats_train*.parquet")))],
               ignore_index=True)
tk = tr[tr.label == 1].groupby("molecule_id").key.first()
keep = set(tk.reset_index().drop_duplicates("key").molecule_id)
print("mode", MODE, "train rows", len(tr), "molecules", tr.molecule_id.nunique(), "truth in pool (unique)", len(keep))


def base_score(d):
    tp = (d.has_spec > 0) & (d.lib < GATE) & (d.lib < 0.5)
    return np.where(tp, 0.7, 1.0) * d.fuse.values


def rr(r):
    return np.where(r <= 25, 1.0 / r, 0.0)


def truth_ranks(d, p=None):
    """truth rank per molecule (99 = outside the top 25) for b5's order (p None) or the ranker output p."""
    b = np.where(d.lib >= GATE, 1000.0 + d.lib, 0.0) + base_score(d)
    d = d.assign(_b=b, _p=0.0 if p is None else p)
    out = {}
    for m, g in d.groupby("molecule_id", sort=True):
        o = g.sort_values("_b", ascending=False, kind="stable")
        lab = o.label.values.copy()
        if p is not None and not (o.lib.values >= GATE).any():
            if MODE == "slot":
                free = np.where(o.has_spec.values == 0)[0]
                if len(free) > 1:
                    lab[free] = lab[free[np.argsort(-o._p.values[free], kind="stable")]]
            else:
                s = final_score(o._p.values, o.has_spec.values, o.lib.values, GATE)
                lab = lab[np.argsort(-s, kind="stable")]
        lab = lab[:25]
        out[m] = int(np.argmax(lab)) + 1 if lab.any() else 99
    return pd.Series(out)


def fit(d, params, rounds):
    if MODE == "slot":
        d = d[d.has_spec == 0]
    d = d.sort_values("molecule_id", kind="stable")
    grp = d.groupby("molecule_id", sort=False).size().values
    ds = lgb.Dataset(d[MODEL_FEATS].values, d.label.values, group=grp, feature_name=MODEL_FEATS, free_raw_data=False)
    return lgb.train(params, ds, rounds)


BASEP = dict(objective="lambdarank", metric="map", eval_at=[1], learning_rate=0.05, verbose=-1, num_threads=2,
             lambdarank_truncation_level=25, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
             bagging_freq=1, seed=0)
GRID = [dict(num_leaves=15, rounds=200), dict(num_leaves=31, rounds=300),
        dict(num_leaves=15, rounds=500, learning_rate=0.03), dict(num_leaves=7, rounds=600, learning_rate=0.03)]

trp = tr[tr.molecule_id.isin(keep)].copy()
mols = np.array(sorted(trp.molecule_id.unique()))
rs = np.random.RandomState(0)
fold = dict(zip(mols, rs.permutation(len(mols)) % 5))
trp["fold"] = trp.molecule_id.map(fold).values
rb = rr(truth_ranks(trp).values)
res = []
for gi, g in enumerate(GRID):
    p = dict(BASEP, **{k: v for k, v in g.items() if k != "rounds"})
    oof = np.zeros(len(trp))
    for f in range(5):
        m = fit(trp[trp.fold != f], p, g["rounds"])
        te = (trp.fold == f).values
        oof[te] = m.predict(trp.loc[te, MODEL_FEATS].values)
    r = rr(truth_ranks(trp, oof).values)
    res.append((r.mean(), gi))
    print("grid", gi, g, "CV MRR", round(r.mean(), 4), "vs base", round(rb.mean(), 4),
          "top1", int((r == 1).sum()), "vs", int((rb == 1).sum()))
best = max(res)[1]
g = GRID[best]
model = fit(trp, dict(BASEP, **{k: v for k, v in g.items() if k != "rounds"}), g["rounds"])
model.save_model(OUT)
imp = sorted(zip(model.feature_importance("gain"), MODEL_FEATS), reverse=True)[:10]
print("chosen", g, "importance", [(f, round(float(v))) for v, f in imp])

summ = {"mode": MODE, "grid": g, "grid_tried": len(GRID), "train_molecules": len(keep),
        "cv": {"base": round(float(rb.mean()), 4), "ranker": round(float(max(res)[0]), 4)}}
for name in ("c4", "c1np", "c1o"):
    f = os.path.join(D, name, f"b5r_feats_{name}.parquet")
    if not os.path.exists(f):
        continue
    d = pd.read_parquet(f)
    b = truth_ranks(d)
    n = truth_ranks(d, model.predict(d[MODEL_FEATS].values)).reindex(b.index)
    x, y = rr(b.values), rr(n.values)
    dd = y - x
    bs = [dd[rs.randint(len(dd), size=len(dd))].mean() for _ in range(4000)]
    o = dict(n=len(b), base=round(float(x.mean()), 4), ranker=round(float(y.mean()), 4), diff=round(float(dd.mean()), 4),
             ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
             top1_base=int((b == 1).sum()), top1_ranker=int((n == 1).sum()),
             top1_up=int(((n == 1) & (b != 1)).sum()), top1_down=int(((n != 1) & (b == 1)).sum()),
             up=int((dd > 0).sum()), down=int((dd < 0).sum()))
    summ[name] = o
    print(name, json.dumps(o))
    pd.DataFrame({"molecule_id": b.index, "base": b.values, "ranker": n.values}).to_csv(
        OUT.replace(".txt", f"_{name}_ranks.csv"), index=False)
json.dump(summ, open(OUT.replace(".txt", "_summary.json"), "w"), indent=1)
