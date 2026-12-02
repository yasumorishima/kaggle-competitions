"""Fit the agree model (ours, 12-02, kaggle-notes #21) on the held-out window rows of analog_feas.py.

Rows: every window row with an >= TAU_A of the given prefixes (enveda-180 800 + np-examples 250 held-out molecules,
analog_feas.py), features as kernels/e3/ours_agwin.FEATS (= analog_feas_eval.FEATS), label = product is the answer.
Reports a molecule-level 5-fold CV (AUC, top-1 of X among the supported rows by logit vs by an), then fits on all rows
and writes the LightGBM model text (embedded zlib + base64 into the kernel cell by build.py agree=1).
Usage: python -I agree_fit.py OUT_MODEL_TXT PREFIX [PREFIX ...]
"""
import os
import sys
import zlib

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels", "e3"))
FEATS = ["an", "ps", "ang", "kind", "add", "n_sib", "n_routes", "fr", "fr_rel", "fr_rank", "heavy", "an_rel", "an_rank",
         "n_sup"]
TAU_A = 0.7
PARAMS = dict(n_estimators=100, learning_rate=0.1, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1, random_state=0)


def features(r):   # = analog_feas_eval.features = ours_agwin.add_features
    g = r.groupby("mol")
    r["fr_rel"] = r.fr - g.fr.transform("max")
    r["fr_rank"] = g.fr.rank(ascending=False, method="min")
    r["an_rel"] = r.an - g.an.transform("max")
    r["an_rank"] = g.an.rank(ascending=False, method="dense")
    r["n_sup"] = g.an.transform(lambda x: (x >= 0.5).sum())
    return r


def main(out, prefixes):
    r = pd.concat([pd.read_parquet(p + "_rows.parquet").assign(set=os.path.basename(p)) for p in prefixes],
                  ignore_index=True)
    r = features(r)
    s = r[r.an >= TAU_A].reset_index(drop=True)
    print(f"rows {len(s)} (an >= {TAU_A}) of {len(r)}, molecules {s.mol.nunique()}, positives {int(s.label.sum())}")
    mols = s.mol.unique()
    rng = np.random.default_rng(0)
    fold = dict(zip(mols, rng.permutation(len(mols)) % 5))
    f = s.mol.map(fold).values
    pred = np.zeros(len(s))
    for k in range(5):
        m = lgb.LGBMClassifier(**PARAMS).fit(s[FEATS].values[f != k], s.label.values[f != k])
        pred[f == k] = m.predict(s[FEATS].values[f == k], raw_score=True)
    s["pred"] = pred
    print(f"CV AUC {roc_auc_score(s.label, pred):.3f} (an alone {roc_auc_score(s.label, s.an):.3f})")
    pos = s[s.groupby("mol").label.transform("max") == 1]
    for name, col in (("logit", "pred"), ("an", "an")):
        top = pos.sort_values(col, ascending=False).groupby("mol").head(1)
        print(f"  molecules with X supported {pos.mol.nunique()}: X first by {name} {top.label.mean():.3f}")
    print(f"  share of supported rows with pred >= -1: {(pred >= -1).mean():.3f} (X: {(pred[s.label == 1] >= -1).mean():.3f})")
    for st, g in s.groupby("set"):
        if g.label.sum() and g.label.sum() < len(g):
            print(f"  set {st}: AUC {roc_auc_score(g.label, g.pred):.3f}")
    m = lgb.LGBMClassifier(**PARAMS).fit(s[FEATS].values, s.label.values)
    txt = m.booster_.model_to_string()
    open(out, "w").write(txt)
    print("model", out, len(txt), "bytes, zlib", len(zlib.compress(txt.encode(), 9)), "bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
