"""Local tool: paired comparison by molecule of W (fp2 fine-tune) against b5x-1 on c4 / c1o / c1np / e180.

    python cmp_w.py V2_DUMP_DIR W_DUMP_DIR B5X_VAL_RANKS W_VALX_RANKS [W_VALR_RANKS] [R_MODEL]

Dump dirs hold <set>/b5r_feats_<set>.parquet (b5r_dump.py with fp2 v2 / with the W weights): base-level ranks (b5's
fusion + tp + gate, before F/AE). The val ranks files (b5x_val pairing) give the full b5x bundle (F+AE) on c4/e180.
With R_MODEL the slot re-ranker R is applied on the W features too (W+R, base level).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "b5r"))
GATE = 0.8


def rr(r):
    return np.where(r <= 25, 1.0 / r, 0.0)


def base_score(d):
    tp = (d.has_spec > 0) & (d.lib < GATE) & (d.lib < 0.5)
    return np.where(tp, 0.7, 1.0) * d.fuse.values


def ranks(d, p=None):
    b = np.where(d.lib >= GATE, 1000.0 + d.lib, 0.0) + base_score(d)
    d = d.assign(_b=b, _p=0.0 if p is None else p)
    out = {}
    for m, g in d.groupby("molecule_id", sort=True):
        o = g.sort_values("_b", ascending=False, kind="stable")
        lab = o.label.values.copy()
        if p is not None and not (o.lib.values >= GATE).any():
            free = np.where(o.has_spec.values == 0)[0]
            if len(free) > 1:
                lab[free] = lab[free[np.argsort(-o._p.values[free], kind="stable")]]
        lab = lab[:25]
        out[m] = int(np.argmax(lab)) + 1 if lab.any() else 99
    return pd.Series(out)


def pair(name, a, b):
    a, b = a.align(b, join="inner")
    x, y = rr(a.values), rr(b.values)
    d = y - x
    rs = np.random.RandomState(0)
    bs = [d[rs.randint(len(d), size=len(d))].mean() for _ in range(4000)]
    print(f"{name:34s} n {len(d)} {x.mean():.4f} -> {y.mean():.4f} dMRR {d.mean():+.4f} "
          f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] top1 {(a == 1).sum()}->{(b == 1).sum()} "
          f"(+{((b == 1) & (a != 1)).sum()}/-{((b != 1) & (a == 1)).sum()}) up {(d > 0).sum()} down {(d < 0).sum()}")
    return d


V2, WD, BX, WX = sys.argv[1:5]
WR = sys.argv[5] if len(sys.argv) > 5 else None
RM = sys.argv[6] if len(sys.argv) > 6 else None
mdl = None
if RM:
    import lightgbm as lgb
    from ours_rankfeat import MODEL_FEATS
    mdl = lgb.Booster(model_file=RM)
for s in ("c4", "c1o", "c1np"):
    f2, fw = f"{V2}/{s}/b5r_feats_{s}.parquet", f"{WD}/{s}/b5r_feats_{s}.parquet"
    if not (os.path.exists(f2) and os.path.exists(fw)):
        continue
    d2, dw = pd.read_parquet(f2), pd.read_parquet(fw)
    b2, bw = ranks(d2), ranks(dw)
    pair(f"{s} base: W vs v2", b2, bw)
    if mdl is not None:
        pair(f"{s} base: W+R vs v2", b2, ranks(dw, mdl.predict(dw[MODEL_FEATS].values)))
        pair(f"{s} base: v2+R vs v2", b2, ranks(d2, mdl.predict(d2[MODEL_FEATS].values)))
bx = pd.read_csv(BX).set_index("molecule_id")
wx = pd.read_csv(WX).set_index("molecule_id")
for cls in ("c4", "e180"):
    ids = bx.index[bx.cls == cls]
    ref = bx.loc[ids, "F" if cls == "c4" else "AE"]   # b5x-1 lists (F+AE; AE inserts nothing on c4, F nothing on e180)
    col = "FAE" if "FAE" in wx.columns else ("F" if cls == "c4" else "AE")
    pair(f"{cls} full: b5x+W vs b5x-1", ref, wx.loc[ids, col])
    if WR:
        wr = pd.read_csv(WR).set_index("molecule_id")
        pair(f"{cls} full: b5x+R+W vs b5x-1", ref, wr.loc[ids, "FAE"])
