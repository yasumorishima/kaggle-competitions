"""Component KN (12-25): own nearest-neighbour survival member. Nonparametric and local like the TabPFN member (which
the therapy-group-weighted validation favours), but built by us: distance = Euclidean on the standardised columns, each
column scaled by |beta| of a ridge Cox fitted on the training rows (a supervised metric, so irrelevant columns do not
dilute the neighbourhoods); risk = -restricted mean of the Kaplan-Meier curve of the k nearest training patients
(distance-weighted, tau = 0.7 quantile of the training event times, as the TabPFN member). Settings fixed before
measuring: k = 50, ridge l2 = 0.5, weights 1/(1 + d/median d). All code own (numpy)."""
import numpy as np
try:                      # inside the single-file kernel CoxL2 is already defined (nvlib_n.py inlined above)
    CoxL2
except NameError:
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from nvlib import CoxL2


def _wkm_rmst(t, e, w, tau):
    o = np.argsort(t, kind='stable'); t, e, w = t[o], e[o], w[o]
    at = w[::-1].cumsum()[::-1]; S = np.cumprod(1 - np.where(e == 1, w / np.maximum(at, 1e-12), 0.0))
    left = np.minimum(np.r_[0.0, t], tau); right = np.minimum(np.r_[t, np.inf], tau)
    return float(((right - left) * np.r_[1.0, S]).sum())


def knn_risk(Xtr, ttr, etr, Xvas, k=50, l2=0.5):
    Xtr = np.asarray(Xtr, float); med = np.nanmedian(Xtr, 0); med = np.where(np.isfinite(med), med, 0.0)
    prep = lambda X: np.where(np.isnan(np.asarray(X, float)), med, np.asarray(X, float))
    Z = prep(Xtr); mu = Z.mean(0); sd = Z.std(0); sd[sd == 0] = 1
    sc = lambda X: np.clip((prep(X) - mu) / sd, -5, 5)
    Ztr = sc(Xtr); ttr = np.asarray(ttr, float); etr = np.asarray(etr, int)
    beta = CoxL2(l2).fit(Ztr, ttr, etr).beta
    a = np.abs(beta); Ztr = Ztr * a
    tau = float(np.quantile(ttr[etr == 1], 0.7)); outs = []
    for X in Xvas:
        Zv = sc(X) * a
        D = np.sqrt(np.maximum((Zv ** 2).sum(1)[:, None] + (Ztr ** 2).sum(1)[None, :] - 2 * Zv @ Ztr.T, 0))
        r = np.empty(len(Zv))
        for i in range(len(Zv)):
            nb = np.argpartition(D[i], k)[:k]; d = D[i, nb]; w = 1.0 / (1.0 + d / (np.median(d) + 1e-9))
            r[i] = -_wkm_rmst(ttr[nb], etr[nb], w, tau)
        outs.append(r)
    return outs


if __name__ == '__main__':
    # OOF: python3 -I knnsurv.py <src_dir> <data_root> <out.npz> [seed0=100]   (5-fold x seeds seed0..seed0+2, TabPFN member's columns)
    import sys
    sys.path.insert(0, sys.argv[1])
    from autocv import Data, columns, recipe
    from sklearn.model_selection import StratifiedKFold
    D = Data(sys.argv[2]); r = recipe({'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf']})
    FR, FS = D.frames(r['late']); cols = columns(FR, r); n = len(D.t); res = {}
    s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    for s in (s0, s0 + 1, s0 + 2):
        a, b = np.full(n, np.nan), np.full(n, np.nan)
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), D.e):
            a[va], b[va] = knn_risk(FR[cols].values[tr], D.t[tr], D.e[tr], [FR[cols].values[va], FS[cols].values[va]])
        res[f'real_{s}'], res[f'sim_{s}'] = a, b; print(s, flush=True)
    np.savez(sys.argv[3], **res)
