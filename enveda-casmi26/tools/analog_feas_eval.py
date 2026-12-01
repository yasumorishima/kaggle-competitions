"""Analog-channel feasibility, part 2 (ours, 12-01, kaggle-notes #21): reachability and the VT-agreement bonus.

Reads the window rows of analog_feas.py (one or more prefixes) and reports
  1. reachability: share of held-out molecules whose answer X is in the window (the VT tier holds it), and in the window
     with spectral support (parent matches the query: an >= tau, all adducts; ps >= tau, [M+H]+/[M-H]- only = i512's PS);
  2. the tier order with a fingerprint score that we do not have offline, simulated: every window row gets
     fz ~ N(0, 1), X gets N(delta, 1); delta is calibrated so that, with no evidence, X is the tier's first candidate in
     58.8% of the reached molecules (ishankarnick's offline number for the tier, i512 notebook). The orders compared:
       none   fz                                   (the exp355 bases: VT without parent evidence)
       ps     fz + 1.0 * ps                        (i512: parent-spectrum evidence, weight 1)
       agree  fz + 1.0 * ps + bonus                (ours on i512)
       agree0 fz + bonus                           (ours on exp355 bases)
     bonus = W * (1 + clip(pred, -3, 3) / 3) for rows with an >= TAU_A and pred >= -1 (v66ag's AGREE rule), pred = a
     LightGBM logit fitted with molecule-level 5-fold CV (the fold that scores a molecule never saw it).
     Check of the calibration: ps should move top-1 by about +0.04 (i512 offline: 0.588 -> 0.627).
  3. W and TAU_A are chosen on half A of the molecules and confirmed on half B.
Usage: python -I analog_feas_eval.py PREFIX [PREFIX ...]
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

FEATS = ["an", "ps", "ang", "kind", "add", "n_sib", "n_routes", "fr", "fr_rel", "fr_rank", "heavy", "an_rel", "an_rank",
         "n_sup"]
RNG = np.random.default_rng(0)
NSIM = 200


def load(prefixes):
    rows, mols = [], []
    for p in prefixes:
        r = pd.read_parquet(p + "_rows.parquet")
        m = pd.read_parquet(p + "_mols.parquet")
        tag = p.rsplit("/", 1)[-1]
        r["set"] = tag
        m["set"] = tag
        rows.append(r)
        mols.append(m)
    return pd.concat(rows, ignore_index=True), pd.concat(mols, ignore_index=True)


def features(r):
    g = r.groupby("mol")
    r["fr_rel"] = r.fr - g.fr.transform("max")
    r["fr_rank"] = g.fr.rank(ascending=False, method="min")
    r["an_rel"] = r.an - g.an.transform("max")
    r["an_rank"] = g.an.rank(ascending=False, method="dense")
    r["n_sup"] = g.an.transform(lambda x: (x >= 0.5).sum())
    return r


def cv_pred(r, tau_a):
    """5-fold molecule-level CV logit for the supported rows (an >= tau_a); others NaN."""
    sup = r[r.an >= tau_a]
    mols = sup.mol.unique()
    fold = dict(zip(mols, RNG.permutation(len(mols)) % 5))
    f = sup.mol.map(fold).values
    pred = np.full(len(sup), np.nan)
    for k in range(5):
        tr, te = f != k, f == k
        if sup.label.values[tr].sum() < 5:
            continue
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        m.fit(sup[FEATS].values[tr], sup.label.values[tr])
        pred[te] = m.predict(sup[FEATS].values[te], raw_score=True)
    out = pd.Series(np.nan, index=r.index)
    out[sup.index] = pred
    return out


def sim_ranks(evs, is_x, n_rest_extra, delta, nsim=NSIM):
    """Rank of X (1 = tier's first candidate) under fz + evidence for each evidence vector in evs, Monte Carlo over
    fz with common random numbers (the same fz draws for every order). n_rest_extra = decoys not in the rows
    (sampled-out unsupported parents), evidence 0."""
    from scipy.stats import norm
    n = len(is_x)
    fz = RNG.standard_normal((nsim, n))
    fz[:, is_x] += delta
    u = RNG.random((nsim, int(n_rest_extra))) if n_rest_extra >= 1 else None
    out = []
    for ev in evs:
        s = fz + ev[None, :]
        sx = s[:, is_x][:, 0]
        better = (s > sx[:, None]).sum(1)
        if u is not None:   # extra decoys with evidence 0: N(0,1) draws, the same uniforms for every order
            better = better + (norm.ppf(u) > sx[:, None]).sum(1)
        out.append(better + 1)
    return out


KEYS = ("none", "ps", "agree", "agree0")


def evaluate(r, mols, delta, w, tau_a, pred, sel_mols):
    out = {k: [] for k in KEYS}
    for mid in sel_mols:
        d = r.loc[r.mol == mid]
        is_x = d.label.values == 1
        mrow = mols.loc[mid]
        rf = mrow.get("rest_factor", np.nan)
        extra = min(3000.0, max(0.0, (rf if np.isfinite(rf) else 1.0) - 1.0) * (d.an < 0.2).sum())
        p = np.nan_to_num(pred.loc[d.index].values, nan=-9.0)
        bonus = np.where((d.an.values >= tau_a) & (p >= -1.0), w * (1 + np.clip(p, -3, 3) / 3), 0.0)
        ps = d.ps.values
        rks = sim_ranks([np.zeros(len(d)), ps, ps + bonus, bonus], is_x, extra, delta)
        for k, rk in zip(KEYS, rks):
            out[k].append(rk)
    res = {}
    for k, v in out.items():
        rk = np.stack(v)                       # molecules x nsim
        res[k] = dict(top1=float((rk == 1).mean()), mrr=float(np.where(rk <= 25, 1.0 / rk, 0).mean()),
                      first_vt=rk == 1, rr=np.where(rk <= 25, 1.0 / rk, 0).mean(1))
    return res


def main(prefixes):
    r, mols = load(prefixes)
    r = features(r)
    mols = mols.set_index("mol")
    print("=== 1. reachability (held-out molecules: structure hidden from pool, spectra from library) ===")
    for s, m in mols.groupby("set"):
        rr = r[r.set == s]
        x = rr[rr.label == 1]
        n = len(m)
        line = [f"{s}: n={n}", f"window rows median {int(m.n_window.median())}",
                f"X in window {x.mol.nunique() / n:.3f} ({x.mol.nunique()})"]
        for t in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
            line.append(f"an>={t}: {(x.an >= t).sum() / n:.3f}")
        for t in (0.5, 0.7, 0.9):
            line.append(f"ps>={t}: {(x.ps >= t).sum() / n:.3f}")
        print("  " + " | ".join(line))
        xs = x[x.an >= 0.5]
        if len(xs):
            print(f"    among X with an>=0.5 ({len(xs)}): products from the same parent+edit (n_sib) median "
                  f"{xs.n_sib.median():.0f}; supported rows (an>=0.5) in the molecule median "
                  f"{rr[rr.mol.isin(xs.mol)].groupby('mol').an.apply(lambda a: (a >= 0.5).sum()).median():.0f}; "
                  f"X is the top-an row (dense rank 1) {(xs.an_rank == 1).mean():.2f}; edit kinds "
                  f"{xs.kind.value_counts().head(6).to_dict()}")
    reached = sorted(r.loc[r.label == 1, "mol"].unique())
    print(f"\n=== 2. tier order (reached molecules {len(reached)}) ===")
    # calibrate delta on all reached molecules, no evidence: top-1 0.588
    best = None
    for delta in np.arange(1.0, 6.01, 0.25):
        res = evaluate(r, mols, delta, 0.0, 9.0, pd.Series(np.nan, index=r.index), reached)
        t1 = res["none"]["top1"]
        if best is None or abs(t1 - 0.588) < abs(best[1] - 0.588):
            best = (delta, t1)
    delta = best[0]
    print(f"  delta {delta:.2f} gives no-evidence top-1 {best[1]:.3f} (target 0.588)")
    half = {m: i % 2 for i, m in enumerate(RNG.permutation(reached))}
    A = [m for m in reached if half[m] == 0]
    B = [m for m in reached if half[m] == 1]
    grid = []
    preds = {}
    for tau_a in (0.5, 0.7, 0.85):
        preds[tau_a] = cv_pred(r, tau_a)
        for w in (0.5, 1.0, 2.0):
            res = evaluate(r, mols, delta, w, tau_a, preds[tau_a], A)
            grid.append((tau_a, w, res["agree"]["mrr"] - res["ps"]["mrr"], res["agree0"]["mrr"] - res["none"]["mrr"]))
            print(f"  half A tau_a {tau_a} W {w}: dMRR vs ps {grid[-1][2]:+.4f}  vs none {grid[-1][3]:+.4f}")
    tau_a, w = max(grid, key=lambda g: g[2] + g[3])[:2]
    print(f"  chosen on half A: tau_a {tau_a} W {w} (v66ag default W 0.5). Tried {len(grid)} settings.")
    for name, sel in (("half B (confirm)", B), ("all reached", reached)):
        for ww in sorted({w, 0.5}):
            res = evaluate(r, mols, delta, ww, tau_a, preds[tau_a], sel)
            f = res["agree"]["first_vt"].mean(1)
            g = res["ps"]["first_vt"].mean(1)
            line = " | ".join(f"{k} top1 {v['top1']:.3f} mrr {v['mrr']:.3f}" for k, v in res.items())
            print(f"  {name} W {ww}: {line}")
            d = f - g
            se = d.std(ddof=1) / np.sqrt(len(d))
            print(f"    first VT candidate == X, agree - ps: {d.mean():+.4f} +- {1.96 * se:.4f} per reached molecule "
                  f"(molecules up {int((d > 0.1).sum())}, down {int((d < -0.1).sum())})")
            dps = res["ps"]["rr"] - res["none"]["rr"]
            for k, base in (("agree", "ps"), ("agree0", "none")):
                dd = res[k]["rr"] - res[base]["rr"]
                print(f"    tier MRR {k} - {base}: {dd.mean():+.4f} +- {1.96 * dd.std(ddof=1) / np.sqrt(len(dd)):.4f}; "
                      f"ratio to the PS effect (ps - none {dps.mean():+.4f}): {dd.mean() / dps.mean():+.2f}")
    # by set
    for s in sorted(r.set.unique()):
        sel = [m for m in reached if mols.loc[m, "set"] == s]
        if len(sel) < 5:
            continue
        res = evaluate(r, mols, delta, w, tau_a, preds[tau_a], sel)
        print(f"  set {s} ({len(sel)} reached): " + " | ".join(f"{k} top1 {v['top1']:.3f} mrr {v['mrr']:.3f}"
                                                              for k, v in res.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
