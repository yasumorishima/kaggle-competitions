"""Train the own b5r re-ranker (LightGBM lambdarank) on the dumped held-out rows and check it on c4.

    python enveda-casmi26/kernels/b5r/train_ranker.py DUMP_DIR [OUT_MODEL]

DUMP_DIR holds train/b5r_feats_train.parquet and c4/b5r_feats_c4.parquet (+ b5r_base_c4.csv), written by
b5r_dump.py (build_dump.py). Settings are chosen by 5-fold grouped CV on the train set only (the c4 molecules,
enveda-np-examples, are never used for fitting or choosing); c4 is the confirmation set. The library gate of b5
stays on top (lib >= 0.8 -> 1000 + lib), as in the kernel.
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ours_rankfeat import FEATS, MODEL_FEATS, final_score  # noqa: E402

D = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "b5r_model.txt")
GATE = 0.8
tr = pd.read_parquet(os.path.join(D, "train", "b5r_feats_train.parquet"))
c4 = pd.read_parquet(os.path.join(D, "c4", "b5r_feats_c4.parquet"))
print("train rows", len(tr), "molecules", tr.molecule_id.nunique(), "with truth in pool",
      tr.groupby("molecule_id").label.max().sum())
print("c4 rows", len(c4), "molecules", c4.molecule_id.nunique())


def base_score(d):
    tp = (d.has_spec > 0) & (d.lib < GATE) & (d.lib < 0.5)
    return np.where(tp, 0.7, 1.0) * d.fuse.values


def ranks(d, s, model=False):
    """rank of the truth per molecule (99 = not in the top 25 / not in pool), gate on top.
    model=True: s is the raw ranker output -> final_score (per molecule exp-normalised, x0.7 as b5's tp rule)."""
    if model:
        s = pd.Series(s, index=d.index).groupby(d.molecule_id).transform(
            lambda x: pd.Series(final_score(x.values, d.loc[x.index, "has_spec"].values, d.loc[x.index, "lib"].values),
                                index=x.index)).values
    d = d.assign(_s=np.where(d.lib >= GATE, 1000.0 + d.lib, 0.0) + s)
    out = {}
    for m, g in d.groupby("molecule_id", sort=False):
        o = g.sort_values("_s", ascending=False, kind="stable")
        lab = o.label.values[:25]
        out[m] = int(np.argmax(lab)) + 1 if lab.any() else 99
    return pd.Series(out)


def rr(r):
    return np.where(r <= 25, 1.0 / r, 0.0)


def fit(d, params, rounds):
    d = d.sort_values("molecule_id", kind="stable")
    grp = d.groupby("molecule_id", sort=False).size().values
    ds = lgb.Dataset(d[MODEL_FEATS].values, d.label.values, group=grp, feature_name=MODEL_FEATS, free_raw_data=False)
    return lgb.train(params, ds, rounds)


BASEP = dict(objective="lambdarank", metric="map", eval_at=[1], learning_rate=0.05, verbose=-1, num_threads=2,
             lambdarank_truncation_level=25, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
             bagging_freq=1, seed=0)
GRID = [dict(num_leaves=15, rounds=200), dict(num_leaves=31, rounds=300), dict(num_leaves=63, rounds=300),
        dict(num_leaves=15, rounds=500, learning_rate=0.03)]

# only molecules whose truth is in the pool teach the ranker
pos = tr.groupby("molecule_id").label.transform("max") > 0
trp = tr[pos].copy()
mols = np.array(sorted(trp.molecule_id.unique()))
rs = np.random.RandomState(0)
fold = dict(zip(mols, rs.permutation(len(mols)) % 5))
trp["fold"] = trp.molecule_id.map(fold)
base_tr = rr(ranks(trp, base_score(trp)).values)
print("train CV base MRR (truth in pool)", round(base_tr.mean(), 4))
res = []
for gi, g in enumerate(GRID):
    p = dict(BASEP, **{k: v for k, v in g.items() if k != "rounds"})
    oof = np.zeros(len(trp))
    for f in range(5):
        m = fit(trp[trp.fold != f], p, g["rounds"])
        te = (trp.fold == f).values
        oof[te] = m.predict(trp.loc[te, MODEL_FEATS].values)
    r = rr(ranks(trp, oof, True).reindex(sorted(trp.molecule_id.unique())).values)
    rb = rr(ranks(trp, base_score(trp)).reindex(sorted(trp.molecule_id.unique())).values)
    res.append((r.mean(), gi))
    print("grid", gi, g, "CV MRR", round(r.mean(), 4), "vs base", round(rb.mean(), 4),
          "top1", int((r == 1).sum()), "vs", int((rb == 1).sum()))
best = max(res)[1]
g = GRID[best]
p = dict(BASEP, **{k: v for k, v in g.items() if k != "rounds"})
model = fit(trp, p, g["rounds"])
model.save_model(OUT)
imp = sorted(zip(model.feature_importance("gain"), MODEL_FEATS), reverse=True)[:12]
print("chosen", g, "importance", [(f, round(float(v))) for v, f in imp])

# ---- confirmation on c4 (never used above) ----
b = ranks(c4, base_score(c4))
n = ranks(c4, model.predict(c4[MODEL_FEATS].values), True).reindex(b.index)
_cp = os.path.join(D, "c4", "b5r_base_c4.csv")
if os.path.exists(_cp):
    chk = pd.read_csv(_cp).set_index("molecule_id").base_rank.reindex(b.index)
    print("base replay matches the submission's ranks:", int((chk.values == b.values).sum()), "/", len(b))
x, y = rr(b.values), rr(n.values)
dd = y - x
bs = [dd[rs.randint(len(dd), size=len(dd))].mean() for _ in range(4000)]
summ = dict(n=len(b), base=round(float(x.mean()), 4), ranker=round(float(y.mean()), 4), diff=round(float(dd.mean()), 4),
            ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
            top1_base=int((b == 1).sum()), top1_ranker=int((n == 1).sum()),
            top1_up=int(((n == 1) & (b != 1)).sum()), top1_down=int(((n != 1) & (b == 1)).sum()),
            up=int((dd > 0).sum()), down=int((dd < 0).sum()), grid=g)
print("C4", json.dumps(summ))
json.dump(summ, open(os.path.join(D, "c4_summary.json"), "w"), indent=1)
pd.DataFrame({"molecule_id": b.index, "base": b.values, "ranker": n.values}).to_csv(os.path.join(D, "c4_ranks.csv"), index=False)
