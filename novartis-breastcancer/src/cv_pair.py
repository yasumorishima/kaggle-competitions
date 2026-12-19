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
from nvlib import load_split, build_features, Prep, CoxL2, cindex, signs_for, SIGN_PRIOR, lgb_cox_obj, prior_penalty
import lightgbm as lgb
from scipy.stats import rankdata

root = sys.argv[1]; REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
base, tabs = load_split(root, 'train')
F = build_features(base, tabs)
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int)

AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
CORE = [c for c in F.columns if not c.startswith(AE_PREF) and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
PRIOR_ONLY = [c for c in CORE if c in SIGN_PRIOR]


def proxy_mask(F):
    """trial-like: ECOG<=1 at first assessment, endocrine partner (no chemo), records in ECOG, QS1 and VS."""
    m = (F['ecog_ECOG_first'] <= 1) & (F['THERAPY4'] == 0) & F['ecog_n'].notna() & F['qs_n'].notna() & F['vs_n'].notna()
    return m.values


PX = proxy_mask(F)
print(f'proxy n={PX.sum()} events={e[PX].sum()} (all n={len(t)})')


def fit_pred(kind, Ftr, ttr, etr, Fva):
    if kind == 'cox0':
        cols, signs = CORE, False
    elif kind == 'A1_sign':
        cols, signs = CORE, True
    elif kind == 'A2_prioronly_sign':
        cols, signs = PRIOR_ONLY, True
    elif kind == 'null':
        return np.zeros(len(Fva))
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
res = {k: {'obs': [], 'px': []} for k in KINDS}
for rep in range(REPS):
    oof = {k: np.zeros(len(t)) for k in KINDS}
    for tri, vai in StratifiedKFold(5, shuffle=True, random_state=int(os.environ.get('NV_SEED0', 100)) + rep).split(F, e):
        for k in KINDS:
            oof[k][vai] = fit_pred(k, F.iloc[tri], t[tri], e[tri], F.iloc[vai])
    for k in KINDS:
        res[k]['obs'].append(cindex(t, e, oof[k]))
        res[k]['px'].append(cindex(t[PX], e[PX], oof[k][PX]))

print(f'reps={REPS}  (paired diffs vs cox0: mean and min..max over reps)')
for k in KINDS:
    o = np.array(res[k]['obs']); x = np.array(res[k]['px'])
    do = o - np.array(res['cox0']['obs']); dx = x - np.array(res['cox0']['px'])
    print(f'{k:18s} obs={o.mean():.4f}±{o.std():.4f} proxy={x.mean():.4f}±{x.std():.4f} '
          f'| d_obs={do.mean():+.4f} [{do.min():+.4f},{do.max():+.4f}] d_px={dx.mean():+.4f} [{dx.min():+.4f},{dx.max():+.4f}]')

from scipy.stats import spearmanr
for k in KINDS: print(k, 'spearman vs cox0 (last rep oof)', round(spearmanr(oof[k], oof['cox0'])[0], 4))
# patient-level bootstrap of the proxy C for cox0 (how noisy is the proxy itself)
rng = np.random.default_rng(0)
idx = np.where(PX)[0]
oo = oof['cox0']
bs = [cindex(t[b], e[b], oo[b]) for b in (rng.choice(idx, len(idx)) for _ in range(200))]
print(f'proxy bootstrap SD (cox0, last rep) = {np.std(bs):.4f}')
