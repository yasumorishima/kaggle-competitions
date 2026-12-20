"""Paired CV of Cox variants vs cox0 on observational CV and the trial-like proxy.

Question measured: within-stratum C on (a) all observational patients and (b) the
trial-like proxy subset (observational patients who would pass typical ribociclib
trial entry and have trial-like complete records). Same folds/seeds for every model.
usage: python3 -I cv_pair.py <data_root> [reps]
"""
import sys, os, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from nvlib import load_split, build_features, Prep, CoxL2, cindex, signs_for, SIGN_PRIOR, lgb_cox_obj, prior_penalty, \
    partB_features, B_VALUE, B_AE, B_LEVEL, LONG_PREF, WeibullAFT, CoxPrior, WeibullPrior, pub_prior_mean, pub_index, \
    LogRankForest
import lightgbm as lgb
from scipy.stats import rankdata

root = sys.argv[1]; REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
base, tabs = load_split(root, 'train')
F = build_features(base, tabs)
F = F.join(partB_features(base, tabs, F.index))  # component B columns (only used by B* kinds)
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int)

AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
CORE = [c for c in F.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
PRIOR_ONLY = [c for c in CORE if c in SIGN_PRIOR]


def proxy_mask(F):
    """trial-like: ECOG<=1 at first assessment, endocrine partner (no chemo), records in ECOG, QS1 and VS."""
    m = (F['ecog_ECOG_first'] <= 1) & (F['THERAPY4'] == 0) & F['ecog_n'].notna() & F['qs_n'].notna() & F['vs_n'].notna()
    return m.values


PX = proxy_mask(F)
print(f'proxy n={PX.sum()} events={e[PX].sum()} (all n={len(t)})')

_memo = {}
def members_de(Ftr, ttr, etr, Fva):
    """coxC members (Cox, Weibull, GBDT on the C5 columns) plus component D/E members, computed once per fold."""
    key = (len(Ftr), float(ttr.sum()), int(Fva.index.size), Fva.index[0])
    if key in _memo:
        return _memo[key]
    _memo.clear()
    cols = [c for c in CORE if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
    cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
    p = Prep().fit(Ftr[cols]); pen, sg = prior_penalty(p.names(), 0.5, 3.0)
    Xtr, Xva = p.transform(Ftr[cols]), p.transform(Fva[cols])
    M = {}
    M['cox'] = CoxL2(pen, sg).fit(Xtr, ttr, etr).predict(Xva)
    M['weib'] = WeibullAFT(pen).fit(Xtr, ttr, etr).predict(Xva)
    params = dict(objective=lgb_cox_obj(ttr, etr), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
                  feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1,
                  seed=0, num_threads=4)
    M['gbdt'] = lgb.train(params, lgb.Dataset(Ftr[cols].values), num_boost_round=250).predict(Fva[cols].values, raw_score=True)
    m0 = pub_prior_mean(p.names(), p.sd)
    for kap in [float(x) for x in os.environ.get('NV_KAPPA', '0.5,1').split(',')]:
        M[f'coxP{kap:g}'] = CoxPrior(pen, sg, kap * m0).fit(Xtr, ttr, etr).predict(Xva)
        M[f'weibP{kap:g}'] = WeibullPrior(pen, kap * m0).fit(Xtr, ttr, etr).predict(Xva)
    M['idx'] = pub_index(Fva)
    if any(k.startswith(('E', 'DE')) for k in KINDS):
        for ml in [int(x) for x in os.environ.get('NV_MINLEAF', '20').split(',')]:
            M[f'rsf{ml}'] = LogRankForest(300, min_leaf=ml, seed=0).fit(Xtr, ttr, etr).predict(Xva)
    _memo[key] = M
    return M


def fit_de(kind, Ftr, ttr, etr, Fva):
    M = members_de(Ftr, ttr, etr, Fva)
    rk = lambda v: rankdata(v) / len(v)
    if kind == 'C5m':                      # coxC (same as C5_blend3_safe)
        return rk(M['cox']) + rk(M['weib']) + rk(M['gbdt'])
    if kind.startswith('D1_k'):            # coxC with Cox/Weibull penalties centred at published log-HRs * kappa
        k = kind[4:]
        return rk(M['coxP' + k]) + rk(M['weibP' + k]) + rk(M['gbdt'])
    if kind == 'D2_idx':                   # coxC + fixed published prognostic index as 4th member
        return rk(M['cox']) + rk(M['weib']) + rk(M['gbdt']) + rk(M['idx'])
    if kind == 'D0_idx':                   # published index alone (no fitting)
        return M['idx']
    if kind.startswith('E0_rsf'):          # own RSF alone
        return M['rsf' + kind[6:]]
    if kind.startswith('E1_add'):          # coxC + RSF as 4th member
        return rk(M['cox']) + rk(M['weib']) + rk(M['gbdt']) + rk(M['rsf' + kind[6:]])
    if kind.startswith('E2_repl'):         # Cox + Weibull + RSF (RSF replaces GBDT)
        return rk(M['cox']) + rk(M['weib']) + rk(M['rsf' + kind[7:]])
    if kind.startswith('DE_add'):          # bundle: D (kappa 0.5) + RSF as 4th member
        return rk(M['coxP0.5']) + rk(M['weibP0.5']) + rk(M['gbdt']) + rk(M['rsf' + kind[6:]])
    if kind.startswith('DE_repl'):         # bundle: D (kappa 0.5), RSF replaces GBDT
        return rk(M['coxP0.5']) + rk(M['weibP0.5']) + rk(M['rsf' + kind[7:]])
    raise ValueError(kind)


def fit_pred(kind, Ftr, ttr, etr, Fva):
    if kind == 'C5m' or kind[:2] in ('D0', 'D1', 'D2', 'E0', 'E1', 'E2', 'DE'):
        return fit_de(kind, Ftr, ttr, etr, Fva)
    if kind == 'cox0':
        cols, signs = CORE, False
    elif kind == 'A1_sign':
        cols, signs = CORE, True
    elif kind == 'A2_prioronly_sign':
        cols, signs = PRIOR_ONLY, True
    elif kind == 'null':
        return np.zeros(len(Fva))
    elif kind == 'B0_nolong':   # ablation: drop record-timing summaries, add nothing
        cols = [c for c in CORE if not c.startswith(LONG_PREF)]
        p = Prep().fit(Ftr[cols]); pen, sg = prior_penalty(p.names(), 0.5, 3.0)
        m = CoxL2(pen, sg).fit(p.transform(Ftr[cols]), ttr, etr)
        return m.predict(p.transform(Fva[cols]))
    elif kind in ('C_weib', 'C1_blend', 'C2_gbdt', 'C3_blend3', 'C4_trialsafe', 'C5_blend3_safe'):
        # component C: a second survival family on the coxB (B4) columns, rank-averaged with coxB
        cols = [c for c in CORE if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
        if kind in ('C4_trialsafe', 'C5_blend3_safe'):
            # coxB minus columns whose meaning/availability differs in the trial: ECG heart rate levels/changes
            # (ECG schedule differs), HR changes, and the in-registry-only AEACNRIB value coding kept as flag only
            cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
        if kind == 'C4_trialsafe':
            p = Prep().fit(Ftr[cols]); pen, sg = prior_penalty(p.names(), 0.5, 3.0)
            return CoxL2(pen, sg).fit(p.transform(Ftr[cols]), ttr, etr).predict(p.transform(Fva[cols]))
        p = Prep().fit(Ftr[cols]); pen, sg = prior_penalty(p.names(), 0.5, 3.0)
        Xtr, Xva = p.transform(Ftr[cols]), p.transform(Fva[cols])
        w = WeibullAFT(pen).fit(Xtr, ttr, etr).predict(Xva)
        if kind == 'C_weib':
            return w
        rk = lambda v: rankdata(v) / len(v)
        cb = CoxL2(pen, sg).fit(Xtr, ttr, etr).predict(Xva)
        if kind == 'C1_blend':
            return rk(cb) + rk(w)
        params = dict(objective=lgb_cox_obj(ttr, etr), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
                      feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1,
                      seed=0, num_threads=4)
        g = lgb.train(params, lgb.Dataset(Ftr[cols].values), num_boost_round=250).predict(Fva[cols].values, raw_score=True)
        if kind == 'C2_gbdt':
            return rk(cb) + rk(g)
        # C3 / C5: Cox + Weibull + GBDT rank average
        return rk(cb) + rk(w) + rk(g)
    elif kind == 'B4':
        # component B, form 2: replace the record-timing summaries (first/last/max/delta/slope) by anchored
        # baseline / late-window levels and their changes (same meaning whenever the visits fall)
        cols = [c for c in CORE if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
        p = Prep().fit(Ftr[cols]); pen, sg = prior_penalty(p.names(), 0.5, 3.0)
        m = CoxL2(pen, sg).fit(p.transform(Ftr[cols]), ttr, etr)
        return m.predict(p.transform(Fva[cols]))
    elif kind.startswith('B'):
        # component B on top of coxA (A5 x3): B1 = value changes, B2 = B1 + dose/AE-type flags, B3 = AE flags only
        extra = {'B1': B_VALUE, 'B2': B_VALUE + B_AE, 'B3': B_AE}[kind.split('_')[0]]
        mult = float(kind.split('x')[1]) if 'x' in kind else 3.0
        cols = CORE + extra
        p = Prep().fit(Ftr[cols]); pen, sg = prior_penalty(p.names(), 0.5, 3.0)
        if mult != 3.0:   # B?_xM: extra (no-prior) B columns get their own multiplier
            isB = np.array([n.startswith('B_') and sg[i] == 0 for i, n in enumerate(p.names())])
            pen = np.where(isB, 0.5 * mult, pen)
        m = CoxL2(pen, sg).fit(p.transform(Ftr[cols]), ttr, etr)
        return m.predict(p.transform(Fva[cols]))
    elif kind.startswith('A5_'):
        mult = float(kind.split('x')[1])
        p = Prep().fit(Ftr[CORE]); pen, sg = prior_penalty(p.names(), 0.5, mult)
        m = CoxL2(pen, sg).fit(p.transform(Ftr[CORE]), ttr, etr)
        return m.predict(p.transform(Fva[CORE]))
    elif kind in ('A3_mono_gbdt', 'A4_blend'):
        mono = [int(SIGN_PRIOR.get(c, 0)) for c in CORE]
        params = dict(objective=lgb_cox_obj(ttr, etr), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
                      feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1,
                      monotone_constraints=mono, monotone_constraints_method='advanced', seed=0, num_threads=4)
        b = lgb.train(params, lgb.Dataset(Ftr[CORE].values), num_boost_round=250)
        g = b.predict(Fva[CORE].values, raw_score=True)
        if kind == 'A3_mono_gbdt':
            return g
        c = fit_pred('A1_sign', Ftr, ttr, etr, Fva)
        return rankdata(c) / len(c) + rankdata(g) / len(g)
    p = Prep().fit(Ftr[cols])
    sg = signs_for(p.names()) if signs else None
    m = CoxL2(0.5, sg).fit(p.transform(Ftr[cols]), ttr, etr)
    return m.predict(p.transform(Fva[cols]))


KINDS = os.environ.get('NV_KINDS', 'cox0,A1_sign,A5_x3,A5_x10').split(',')
REF = os.environ.get('NV_REF', 'cox0')
res = {k: {'obs': [], 'px': []} for k in KINDS}
for rep in range(REPS):
    oof = {k: np.zeros(len(t)) for k in KINDS}
    for tri, vai in StratifiedKFold(5, shuffle=True, random_state=int(os.environ.get('NV_SEED0', 100)) + rep).split(F, e):
        for k in KINDS:
            oof[k][vai] = fit_pred(k, F.iloc[tri], t[tri], e[tri], F.iloc[vai])
    for k in KINDS:
        res[k]['obs'].append(cindex(t, e, oof[k]))
        res[k]['px'].append(cindex(t[PX], e[PX], oof[k][PX]))

print(f'reps={REPS}  (paired diffs vs {REF}: mean and min..max over reps)')
for k in KINDS:
    o = np.array(res[k]['obs']); x = np.array(res[k]['px'])
    do = o - np.array(res[REF]['obs']); dx = x - np.array(res[REF]['px'])
    ci = lambda d: 2.776 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
    print(f'{k:18s} 95%CI(t,5 reps) d_obs=[{do.mean()-ci(do):+.4f},{do.mean()+ci(do):+.4f}] d_px=[{dx.mean()-ci(dx):+.4f},{dx.mean()+ci(dx):+.4f}]')
    print(f'{k:18s} obs={o.mean():.4f}±{o.std():.4f} proxy={x.mean():.4f}±{x.std():.4f} '
          f'| d_obs={do.mean():+.4f} [{do.min():+.4f},{do.max():+.4f}] d_px={dx.mean():+.4f} [{dx.min():+.4f},{dx.max():+.4f}]')

from scipy.stats import spearmanr
for k in KINDS: print(k, f'spearman vs {REF} (last rep oof)', round(spearmanr(oof[k], oof[REF])[0], 4))
# patient-level bootstrap of the proxy C for cox0 (how noisy is the proxy itself)
rng = np.random.default_rng(0)
idx = np.where(PX)[0]
oo = oof[REF]
bs = [cindex(t[b], e[b], oo[b]) for b in (rng.choice(idx, len(idx)) for _ in range(200))]
print(f'proxy bootstrap SD ({REF}, last rep) = {np.std(bs):.4f}')
