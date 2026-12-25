"""Components HT / SB / DRO (12-26): own Cox members built around the three therapy groups.
The test's trial half is MONALEESA-like: premenopausal (MENOSTAT==1), postmenopausal + fulvestrant (THERAPY1==1) and the
rest (aromatase inhibitor) in roughly equal thirds, while training is 70% the AI group. The therapy-group-weighted
validation (w_equal_thirds, LOGO) matched our public-LB order best, so each member targets the groups in one way:
  HT  : heterogeneous treatment effect. Pooled Cox on [X, X*pre, X*fulv]; the group deviations get 4x the ridge of the
        shared effects (so small groups borrow the shared coefficients). Risk = linear predictor.
  SB  : stratified baseline. Cox with one Breslow baseline hazard per group (shared beta); risk = -RMST(tau) of each
        patient under the own group's baseline, so the cross-group order does not assume proportional hazards.
  DRO : group-robust Cox. Pooled risk sets, but the loss is a soft maximum over the groups of each group's per-event
        partial-likelihood loss relative to beta = 0 (temperature = half the mean |gain| of the plain ridge fit),
        so the coefficients have to work in the worst group, not only in the AI majority.
Settings fixed before measuring: ridge l2 = 0.5 on standardised columns (as coxN's Cox), interaction l2 = 2.0, tau = 0.7
quantile of the training event times (as KN / TabPFN). Group of a patient with missing MENOSTAT: postmenopausal.
All code own (numpy / scipy)."""
import numpy as np
from scipy.optimize import minimize

GL2, GL2_INT = 0.5, 2.0


def groups_of(meno, ther1):
    meno = np.asarray(meno, float); ther1 = np.asarray(ther1, float)
    pre = meno == 1; fulv = (~pre) & (ther1 == 1)
    return np.where(pre, 0, np.where(fulv, 1, 2))


def _std(Xtr, with_sd=False):
    Xtr = np.asarray(Xtr, float); med = np.nanmedian(Xtr, 0); med = np.where(np.isfinite(med), med, 0.0)
    prep = lambda X: np.where(np.isnan(np.asarray(X, float)), med, np.asarray(X, float))
    Z = prep(Xtr); mu = Z.mean(0); sd = Z.std(0); sd[sd == 0] = 1
    f = lambda X: np.clip((prep(X) - mu) / sd, -5, 5)
    return (f, sd) if with_sd else f


class _Sorted:
    """training rows sorted by time (descending) with the Breslow tie index."""
    def __init__(self, X, t, e):
        o = np.argsort(-t, kind='stable'); self.o = o
        self.X, self.t, self.e = X[o], t[o].astype(float), e[o].astype(float)
        self.idx = np.searchsorted(-self.t, -self.t, side='right') - 1     # last position of each tie block

    def parts(self, beta):
        """per-row loss contribution (events only) and gradient rows, pooled risk sets."""
        eta = self.X @ beta; m = eta.max(); w = np.exp(eta - m)
        cw = np.cumsum(w); cwx = np.cumsum(w[:, None] * self.X, 0)
        l = -(self.e * (eta - m - np.log(cw[self.idx])))
        G = -(self.e[:, None] * (self.X - cwx[self.idx] / cw[self.idx][:, None]))
        return l, G


def _fit_pooled(X, t, e, l2, m=None, bounds=None):
    S = _Sorted(X, t, e); ne = S.e.sum(); m = np.zeros(X.shape[1]) if m is None else np.asarray(m, float)
    def f(b):
        l, G = S.parts(b); d = b - m; return l.sum() / ne + np.sum(l2 * d * d), G.sum(0) / ne + 2 * l2 * d
    x0 = m if bounds is None else np.clip(m, [lo if lo is not None else -np.inf for lo, _ in bounds],
                                          [hi if hi is not None else np.inf for _, hi in bounds])
    return minimize(f, x0, jac=True, method='L-BFGS-B', bounds=bounds).x


def _prior(names, sd):
    """coxN's Cox penalty structure (nvlib_n: documented-column priors only): l2 0.5 with a sign prior, 1.5 without;
    centre = 0.5 x published log-HR on the standardised scale; sign bounds."""
    try:
        prior_penalty, pub_prior_mean            # inlined in the single-file kernel
        pp, pm = prior_penalty, pub_prior_mean
    except NameError:
        import nvlib_n
        pp, pm = nvlib_n.prior_penalty, nvlib_n.pub_prior_mean
    pen, sg = pp(list(names), 0.5, 3.0); m0 = 0.5 * pm(list(names), sd)
    bounds = [(0, None) if v > 0 else (None, 0) if v < 0 else (None, None) for v in sg]
    return pen, m0, bounds


def _fit_strat(X, t, e, g, l2):
    Ss = [_Sorted(X[g == k], t[g == k], e[g == k]) for k in np.unique(g)]; ne = e.sum()
    def f(b):
        v, gr = 0.0, 0.0
        for S in Ss:
            l, G = S.parts(b); v += l.sum(); gr = gr + G.sum(0)
        return v / ne + np.sum(l2 * b * b), gr / ne + 2 * l2 * b
    return minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B').x


def _fit_dro(X, t, e, g, l2):
    S = _Sorted(X, t, e); gs = g[S.o]; ks = [k for k in np.unique(gs) if S.e[gs == k].sum() > 0]
    msk = [(gs == k) & (S.e == 1) for k in ks]
    l0, _ = S.parts(np.zeros(X.shape[1])); base = np.array([l0[m].mean() for m in msk])
    b_r = _fit_pooled(X, t, e, l2)
    lr, _ = S.parts(b_r); tau = 0.5 * np.mean(np.abs(np.array([lr[m].mean() for m in msk]) - base)) + 1e-6
    def f(b):
        l, G = S.parts(b); L = np.array([l[m].mean() for m in msk]) - base
        z = L / tau; zm = z.max(); q = np.exp(z - zm); q /= q.sum()
        v = tau * (zm + np.log(np.exp(z - zm).sum())); gr = sum(q[j] * G[m].mean(0) for j, m in enumerate(msk))
        return v + np.sum(l2 * b * b), gr + 2 * l2 * b
    return minimize(f, b_r, jac=True, method='L-BFGS-B').x


def _rmst(H, tgrid, tau, eta):
    """-RMST up to tau for S(t) = exp(-H(t) exp(eta)); H is a step function on tgrid (increasing times)."""
    keep = tgrid < tau; tg = np.r_[0.0, tgrid[keep], tau]; Hs = np.r_[0.0, H[keep]]
    S = np.exp(-np.outer(np.exp(eta), Hs))              # n x steps, value on [tg[j], tg[j+1])
    return -(S * np.diff(tg)[None, :]).sum(1)


def _breslow(eta, t, e):
    ut = np.unique(t[e == 1]); r = np.exp(eta)
    at = np.array([r[t >= u].sum() for u in ut]); d = np.array([((t == u) & (e == 1)).sum() for u in ut])
    return ut, np.cumsum(d / at)


def grp_risk(kind, Xtr, ttr, etr, gtr, Xvas, gvas, shuffle_seed=None, names=None, pool=None):
    """risk (higher = earlier progression) of each validation frame for member kind in
    {'HT', 'SB', 'DRO', 'R' (plain ridge: control), 'Rp' (coxN's prior Cox: control), 'HTp' (coxN's prior Cox + group
    interactions with 4x the column's penalty, centred at 0, free sign)}; names (column names) needed for Rp / HTp."""
    sc, sdv = _std(Xtr, True); Z = sc(Xtr); ttr = np.asarray(ttr, float); etr = np.asarray(etr, int); gtr = np.asarray(gtr)
    if shuffle_seed is not None:                         # control: features no longer belong to their outcome
        Z = Z[np.random.default_rng(shuffle_seed).permutation(len(Z))]
    if kind == 'HT':
        aug = lambda A, g: np.hstack([A, A * (g == 0)[:, None], A * (g == 1)[:, None]])
        p = Z.shape[1]; l2 = np.r_[np.full(p, GL2), np.full(2 * p, GL2_INT)]
        b = _fit_pooled(aug(Z, gtr), ttr, etr, l2)
        return [aug(sc(X), np.asarray(gv)) @ b for X, gv in zip(Xvas, gvas)]
    if kind == 'WS':                                    # within-group standardised features (pool = (X, g) without outcomes:
        Xp, gp = pool                                   # training + test rows), plus the 2 group indicators; ridge Cox
        med = np.nanmedian(np.asarray(Xtr, float), 0); med = np.where(np.isfinite(med), med, 0.0)
        fill = lambda X: np.where(np.isnan(np.asarray(X, float)), med, np.asarray(X, float))
        P = fill(Xp); gp = np.asarray(gp); st = {}
        for k in np.unique(gp):
            mu = P[gp == k].mean(0); sd = P[gp == k].std(0); sd[sd < 1e-9] = 1; st[k] = (mu, sd)
        def ws(X, g):
            A = fill(X); Zs = np.zeros_like(A)
            for k in np.unique(g):
                q = g == k; mu, sd = st.get(k, (P.mean(0), np.where(P.std(0) < 1e-9, 1, P.std(0))))
                Zs[q] = np.clip((A[q] - mu) / sd, -5, 5)
            return np.hstack([Zs, np.c_[(g == 0), (g == 1)].astype(float)])
        Zw = ws(Xtr, gtr)
        if shuffle_seed is not None:
            Zw = Zw[np.random.default_rng(shuffle_seed).permutation(len(Zw))]
        b = _fit_pooled(Zw, ttr, etr, GL2)
        return [ws(X, np.asarray(gv)) @ b for X, gv in zip(Xvas, gvas)]
    if kind == 'R':
        b = _fit_pooled(Z, ttr, etr, GL2)
        return [sc(X) @ b for X in Xvas]
    if kind in ('Rp', 'HTp'):
        pen, m0, bd = _prior(names, sdv)
        if kind == 'Rp':
            b = _fit_pooled(Z, ttr, etr, pen, m0, bd)
            return [sc(X) @ b for X in Xvas]
        aug = lambda A, g: np.hstack([A, A * (g == 0)[:, None], A * (g == 1)[:, None]])
        p = Z.shape[1]
        b = _fit_pooled(aug(Z, gtr), ttr, etr, np.r_[pen, 4 * pen, 4 * pen], np.r_[m0, np.zeros(2 * p)], bd + [(None, None)] * (2 * p))
        return [aug(sc(X), np.asarray(gv)) @ b for X, gv in zip(Xvas, gvas)]
    if kind == 'GBg':                                   # nonlinear HTE: global GBDT (coxN's settings) + per-group boosting
        try:
            lgb_cox_obj
            obj_f = lgb_cox_obj
        except NameError:
            from nvlib import lgb_cox_obj as obj_f
        import lightgbm as lgb
        Xr = np.asarray(Xtr, float)
        if shuffle_seed is not None:
            Xr = Xr[np.random.default_rng(shuffle_seed).permutation(len(Xr))]
        P = dict(learning_rate=0.02, num_leaves=5, min_data_in_leaf=40, feature_fraction=0.5, bagging_fraction=0.8,
                 bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=2)
        m0 = lgb.train(dict(P, objective=obj_f(ttr, etr)), lgb.Dataset(Xr), 250)
        f0 = m0.predict(Xr, raw_score=True); mk = {}
        for k in np.unique(gtr):
            q = gtr == k
            if q.sum() < 100 or etr[q].sum() < 30:
                continue
            mk[k] = lgb.train(dict(P, objective=obj_f(ttr[q], etr[q]), num_leaves=3, min_data_in_leaf=20),
                              lgb.Dataset(Xr[q], init_score=f0[q]), 60)
        outs = []
        for X, gv in zip(Xvas, gvas):
            X = np.asarray(X, float); gv = np.asarray(gv); r = m0.predict(X, raw_score=True)
            for k, m in mk.items():
                q = gv == k
                if q.any():
                    r[q] = r[q] + m.predict(X[q], raw_score=True)
            outs.append(r)
        return outs
    if kind == 'DRO':
        b = _fit_dro(Z, ttr, etr, gtr, GL2)
        return [sc(X) @ b for X in Xvas]
    if kind == 'SB':
        b = _fit_strat(Z, ttr, etr, gtr, GL2); tau = float(np.quantile(ttr[etr == 1], 0.7)); eta = Z @ b
        base = {k: _breslow(eta[gtr == k], ttr[gtr == k], etr[gtr == k]) for k in np.unique(gtr)}
        pooled = _breslow(eta, ttr, etr)
        outs = []
        for X, gv in zip(Xvas, gvas):
            gv = np.asarray(gv); ev = sc(X) @ b; r = np.empty(len(ev))
            for k in np.unique(gv):
                m = gv == k; ut, H = base.get(k, pooled); r[m] = _rmst(H, ut, tau, ev[m])
            outs.append(r)                               # r = -RMST: higher = earlier progression
        return outs
    raise ValueError(kind)


if __name__ == '__main__':
    # OOF: [NV_SHUF=1] python3 -I grpmem.py <src_dir> <data_root> <kind> <out.npz> [seed0=100]
    # 5-fold x seeds seed0..seed0+2 on the TabPFN / KN member's columns; also runs under logo_patch.py (LOGO folds)
    import sys, os
    sys.path.insert(0, sys.argv[1])
    from autocv import Data, columns, recipe
    from sklearn.model_selection import StratifiedKFold
    D = Data(sys.argv[2]); kind, out = sys.argv[3], sys.argv[4]; r = recipe({'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf']})
    FR, FS = D.frames(r['late']); cols = columns(FR, r); n = len(D.t); res = {}
    g = groups_of(D.base['MENOSTAT'].values, D.base['THERAPY1'].values)
    shuf = os.environ.get('NV_SHUF') == '1'
    s0 = int(sys.argv[5]) if len(sys.argv) > 5 else 100
    for s in (s0, s0 + 1, s0 + 2):
        a, b = np.full(n, np.nan), np.full(n, np.nan)
        for j, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), D.e)):
            a[va], b[va] = grp_risk(kind, FR[cols].values[tr], D.t[tr], D.e[tr], g[tr], [FR[cols].values[va], FS[cols].values[va]],
                                    [g[va], g[va]], shuffle_seed=(s * 10 + j) if shuf else None, names=cols,
                                    pool=(FR[cols].values, g))
        assert np.isfinite(a).all() and np.isfinite(b).all()
        res[f'real_{s}'], res[f'sim_{s}'] = a, b; print(kind, s, flush=True)
    np.savez(out, **res)
