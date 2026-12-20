"""Local CV for own baselines. usage: python3 -I cv.py <data_root>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata
from nvlib import load_split, build_features, Prep, CoxL2, cindex, lgb_cox_obj

root = sys.argv[1]
base, tabs = load_split(root, 'train')
F = build_features(base, tabs)
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int)
print('features', F.shape)

AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
sets = {
    'all': list(F.columns),
    'noAEdetail': [c for c in F.columns if not c.startswith(AE_PREF)],
    'core': [c for c in F.columns if not c.startswith(AE_PREF) and not c.endswith(('_n', 'lastday'))
             and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')],
}

def run(model, cols, reps=3, **kw):
    out = []
    oof_all = np.zeros(len(t))
    for rep in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=rep)
        oof = np.zeros(len(t))
        for tri, vai in skf.split(F, e):
            Ftr, Fva = F.iloc[tri][cols], F.iloc[vai][cols]
            if model == 'cox':
                p = Prep().fit(Ftr)
                m = CoxL2(kw.get('l2', 0.05)).fit(p.transform(Ftr), t[tri], e[tri])
                oof[vai] = m.predict(p.transform(Fva))
            else:
                ds = lgb.Dataset(Ftr.values, free_raw_data=False)
                params = dict(objective=lgb_cox_obj(t[tri], e[tri]), learning_rate=0.02, num_leaves=kw.get('nl', 7),
                              min_data_in_leaf=kw.get('mdl', 30), feature_fraction=0.5, bagging_fraction=0.8,
                              bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=rep)
                b = lgb.train(params, ds, num_boost_round=kw.get('nr', 300))
                oof[vai] = b.predict(Fva.values, raw_score=True)
        out.append(cindex(t, e, oof)); oof_all += rankdata(oof)
    return np.mean(out), np.std(out), oof_all

res = {}
for name, cols in sets.items():
    for l2 in [0.01, 0.05, 0.2]:
        m, s, o = run('cox', cols, l2=l2); res[('cox', name, l2)] = o
        print(f'cox  {name:10s} l2={l2:<5} C={m:.4f}±{s:.4f}', flush=True)
    for nr in [200, 500]:
        m, s, o = run('lgb', cols, nr=nr); res[('lgb', name, nr)] = o
        print(f'lgb  {name:10s} nr={nr:<5} C={m:.4f}±{s:.4f}', flush=True)
for name in sets:
    blend = res[('cox', name, 0.2)] + res[('lgb', name, 500)]
    print('blend', name, round(cindex(t, e, blend), 4))
