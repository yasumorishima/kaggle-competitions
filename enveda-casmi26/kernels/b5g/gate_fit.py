"""Offline fit and paired comparison of the b5g gate verifier (own code; reads the b5g_val dumps, never a submission).

    python3 gate_fit.py <dir with b5g_val_c4.pkl and b5g_val_c1np.pkl> [out_model.txt]

b5's library gate puts every candidate whose own library spectrum matches at entropy >= 0.8 at rank 1 (score +1000).
On np-examples with their spectra out of the library (c4, class 2) the gated hit is always another structure; with
only their np-examples rows out (c1np, class 1, same molecules) the hit is mostly the truth. The verifier is a small
LightGBM classifier on molecule-level features of the gated hit (how unique the match is, how the gate-free ranker,
fp2 and analog channels see the hit against the best other candidate), fitted with molecule-grouped 5-fold CV over
both conditions (the same molecule never sits in train and test). Rule: when P(hit is the truth) < THETA, the hit
moves to rank 2 and the gate-free ranker's best other candidate takes rank 1 (rest by the ranker). Reported per
condition: MRR@25 change, molecules up / down, bootstrap 95% interval, at each THETA.
"""
import pickle
import sys

import lightgbm as lgb
import numpy as np

from ours_gate import GATE_FEATS as FEATS, gate_feats

GATE = 0.8


def mol_rows(d):
    return gate_feats(d["lib"], d["pred"], d["ll"], d["ana"], d["nlib"], d["nspec"], d["adduct"], d["mz"])


def lists(d, demote):
    """Base b5 order (gate +1000) or the demoted order (hit at rank 2, the ranker's best other at 1)."""
    lib, pred, c = d["lib"].astype(float), d["pred"], d["cands"]
    score = np.where(lib >= GATE, 1000.0 + lib, 0.0) + pred
    order = list(np.argsort(-score, kind="stable"))
    if demote:
        h = int(np.argmax(lib))
        rest = [i for i in np.argsort(-pred, kind="stable") if i != h]
        order = rest[:1] + [h] + rest[1:]
    return [c[i] for i in order[:25]]


def rr(L, k):
    return 1.0 / (L.index(k) + 1) if k in L else 0.0


def main(d, out_model=None):
    data = {}
    for cond in ("c4", "c1np"):
        p = pickle.load(open(f"{d}/b5g_val_{cond}.pkl", "rb"))
        for m, dd in p["dump"].items():
            k = p["truth"][m][0]
            data[(cond, m)] = (k, dd)
    rows, keys, y, grp = [], [], [], []
    base_rr, dem_rr = {}, {}
    for (cond, m), (k, dd) in data.items():
        base_rr[(cond, m)] = rr(lists(dd, False), k)
        if dd["lib"].max() < GATE or len(dd["cands"]) < 2:
            continue
        h, fl = mol_rows(dd)
        dem_rr[(cond, m)] = rr(lists(dd, True), k)
        rows.append(fl)
        keys.append((cond, m))
        y.append(int(dd["cands"][h] == k))
        grp.append(k)   # molecule key (same molecule in both conditions)
    X, y = np.array(rows, float), np.array(y)
    print("gated molecules", len(y), "hit is truth", int(y.sum()),
          {c: (sum(1 for kk in keys if kk[0] == c), int(sum(yy for kk, yy in zip(keys, y) if kk[0] == c))) for c in ("c4", "c1np")})
    ug = sorted(set(grp))
    rs = np.random.RandomState(0)
    fold = dict(zip(ug, rs.permutation(len(ug)) % 5))
    fo = np.array([fold[g] for g in grp])
    prm = dict(objective="binary", learning_rate=0.05, num_leaves=7, min_data_in_leaf=10, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=1)
    oof = np.zeros(len(y))
    for k in range(5):
        tr, te = fo != k, fo == k
        b = lgb.train(prm, lgb.Dataset(X[tr], y[tr]), num_boost_round=150)
        oof[te] = b.predict(X[te])
    from sklearn.metrics import roc_auc_score
    print("OOF AUC", round(roc_auc_score(y, oof), 3), "libmax AUC", round(roc_auc_score(y, X[:, 0]), 3),
          "pred_gap AUC", round(roc_auc_score(y, X[:, FEATS.index("pred_gap")]), 3))
    # paired comparison per condition, all molecules (ungated unchanged)
    bs = np.random.RandomState(1)
    pk = dict(zip(keys, oof))
    for th in (0.1, 0.2, 0.3, 0.4, 0.5, 1.01):
        out = []
        for cond in ("c4", "c1np"):
            ms = [km for km in base_rr if km[0] == cond]
            dlt = np.array([(dem_rr[km] if km in pk and pk[km] < th else base_rr[km]) - base_rr[km] for km in ms])
            ci = np.percentile([dlt[bs.randint(len(dlt), size=len(dlt))].mean() for _ in range(2000)], [2.5, 97.5])
            nd = sum(1 for km in ms if km in pk and pk[km] < th)
            out.append(f"{cond}: demoted {nd} dMRR {dlt.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] up {(dlt > 0).sum()} down {(dlt < 0).sum()} sumRR {dlt.sum():+.2f}")
        print(f"theta {th}:", " | ".join(out))
    print("base MRR", {c: round(np.mean([v for km, v in base_rr.items() if km[0] == c]), 4) for c in ("c4", "c1np")})
    imp = lgb.train(prm, lgb.Dataset(X, y), num_boost_round=150)
    print("gain", sorted(zip(imp.feature_importance("gain").round(1), FEATS), reverse=True)[:8])
    if out_model:
        open(out_model, "w").write(imp.model_to_string())
        print("wrote", out_model)
    pickle.dump(dict(keys=keys, oof=oof, y=y, X=X, base=base_rr, dem=dem_rr), open(f"{d}/gate_oof.pkl", "wb"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
