"""Component G: TabPFN v2 (pretrained weights as a component) on censoring-free targets of our own.

TabPFN has no survival loss, so each training patient gets the jackknife pseudo-value of the restricted mean PFS up to
tau (Andersen 2004): n*RMST(all) - (n-1)*RMST(without i). It is a plain regression target whose conditional mean is the
restricted mean survival, censored patients included. Risk = -prediction.

    python tabmember.py <data_root> <weights_dir> <out.npz> [seeds=100,101,102] [variant=g]
      g       coxG's member: tau = 0.7 quantile of the event times, coxDE's 75 columns
      multi3  mean rank of three members, tau at the 0.4, 0.7 and 0.95 quantiles (early, middle, late progression)
      wide    g plus every adverse-event / history / co-medication column that varies in training
      icl     TabICL v2 instead of TabPFN, same target and columns as g
      gj      g plus component J (prior-treatment course)
      lite    g on the columns with a published prognostic sign only
      spfn    SurvivalPFN v0.1 (Qi, Balazadeh et al., Apache 2.0, pretrained on synthetic censored data) on the same
              columns, fed the censored times directly (no pseudo-value); risk = -restricted mean of its predicted
              event-time distribution (search1225, 12-25)
"""
import os
import sys
import numpy as np

os.environ.setdefault('TABPFN_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')


def km_rmst(t, e, tau, w):
    """restricted mean of the Kaplan-Meier curve for each weight column of w (patients x K)."""
    o = np.argsort(t, kind='stable'); t = t[o]; e = e[o].astype(float); w = w[o]
    ut, first = np.unique(t, return_index=True)
    risk = w[::-1].cumsum(0)[::-1][first]
    d = np.add.reduceat(w * e[:, None], first, axis=0)
    S = np.cumprod(1 - d / np.maximum(risk, 1e-12), axis=0)
    left = np.minimum(np.r_[0.0, ut], tau); right = np.minimum(np.r_[ut, np.inf], tau)
    S = np.vstack([np.ones((1, w.shape[1])), S])
    return ((right - left)[:, None] * S).sum(0)


def pseudo_rmst(t, e, tau):
    n = len(t)
    W = np.ones((n, n + 1)); W[np.arange(n), np.arange(1, n + 1)] = 0        # column 0 = all, column i+1 = without i
    r = km_rmst(np.asarray(t, float), np.asarray(e), tau, W)
    return n * r[0] - (n - 1) * r[1:]


def icl_risk(Xtr, ttr, etr, Xvas, weights_dir, q=0.7, seed=0, n_est=8):
    """the same target through TabICL v2 (Inria Soda, BSD 3-Clause), a differently built pretrained table model"""
    from tabicl import TabICLRegressor
    y = pseudo_rmst(ttr, etr, float(np.quantile(np.asarray(ttr)[np.asarray(etr) == 1], q)))
    m = TabICLRegressor(model_path=os.path.join(weights_dir, 'tabicl-regressor-v2-20260212.ckpt'), allow_auto_download=False,
                        n_estimators=n_est, random_state=seed, device='cpu')
    m.fit(np.asarray(Xtr, np.float32), y)
    return [-np.asarray(m.predict(np.asarray(X, np.float32)), float) for X in Xvas]


def spfn_risk(Xtr, ttr, etr, Xvas, weights_dir, q=0.7, seed=0):
    """SurvivalPFN v0.1 as a member: own median imputation + scaling (training fold only), time counted from the
    Day 99 landmark, risk = -RMST of the predicted distribution. q is unused (kept for the common call)."""
    import torch
    from survivalpfn import SurvivalEstimator
    torch.manual_seed(seed)
    Xtr = np.asarray(Xtr, float); med = np.nanmedian(Xtr, 0); med = np.where(np.isfinite(med), med, 0.0)
    prep = lambda X: np.where(np.isnan(np.asarray(X, float)), med, np.asarray(X, float))
    Z = prep(Xtr); mu = Z.mean(0); sd = Z.std(0); sd[sd == 0] = 1
    sc = lambda X: np.clip((prep(X) - mu) / sd, -5, 5).astype(np.float32)
    est = SurvivalEstimator(device='cpu', model_path=os.path.join(weights_dir, 'survivalpfn_v0.1.pt'))
    est.fit(X=sc(Xtr), delta=np.asarray(etr, np.float32), T=(np.asarray(ttr, float) - 99.0).astype(np.float32))
    return [-est.predict_event_time(sc(X), type='rmst') for X in Xvas]


def tab_risk(Xtr, ttr, etr, Xvas, weights_dir, n_est=8, q=0.7, seed=0):
    from tabpfn import TabPFNRegressor
    tau = float(np.quantile(np.asarray(ttr)[np.asarray(etr) == 1], q))
    y = pseudo_rmst(ttr, etr, tau)
    m = TabPFNRegressor(model_path=os.path.join(weights_dir, 'tabpfn-v2-regressor.ckpt'), n_estimators=n_est,
                        random_state=seed, device='cpu', ignore_pretraining_limits=True)
    m.fit(np.asarray(Xtr, np.float32), y)
    return [-np.asarray(m.predict(np.asarray(X, np.float32), output_type='mean')) for X in Xvas]


if __name__ == '__main__':
    import time
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from autocv import Data, columns, recipe
    from sklearn.model_selection import StratifiedKFold
    torch.set_num_threads(int(os.environ.get('NV_THREADS', '4')))
    root, wd, out = sys.argv[1:4]; var = sys.argv[5] if len(sys.argv) > 5 else 'g'
    seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else '100,101,102').split(',')]
    D = Data(root); r = recipe({'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf']})
    FR, FS = D.frames(r['late']); cols = columns(FR, r)
    if var == 'gj':
        cols = columns(FR, dict(r, extra=['J_']))
    elif var == 'wide':
        cols = cols + [c for c in FR.columns if c not in cols and c.startswith(('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_'))
                       and FR[c].nunique() > 1]
    elif var == 'lite':
        from nvlib import signs_for
        cols = [c for c, g in zip(cols, signs_for(cols)) if g != 0]
    qs = (0.4, 0.7, 0.95) if var == 'multi3' else (0.7,)
    rank = lambda v: np.argsort(np.argsort(v)) / len(v)
    n = len(D.t); res = {}
    for s in seeds:
        a, b = np.full(n, np.nan), np.full(n, np.nan)
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), D.e):
            t0 = time.time()
            fit = {'icl': icl_risk, 'spfn': spfn_risk}.get(var, tab_risk)
            P = [fit(FR[cols].values[tr], D.t[tr], D.e[tr], [FR[cols].values[va], FS[cols].values[va]], wd, q=q) for q in qs]
            a[va], b[va] = [np.mean([rank(p[j]) if len(qs) > 1 else p[j] for p in P], 0) for j in (0, 1)]
            print(var, s, len(cols), 'cols', round(time.time() - t0, 1), 's', flush=True)
        res[f'real_{s}'], res[f'sim_{s}'] = a, b
        np.savez(out, **res)
