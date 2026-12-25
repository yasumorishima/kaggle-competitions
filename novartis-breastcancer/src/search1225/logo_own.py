"""(12-25 val) LOGO-3 predictions of the autocv-recipe own parts of the submitted versions (cox0, coxA, coxB, coxC, coxD,
coxF, coxDE own 4, coxJ own 4, coxM own 4, coxDE's forest, coxL's liver-prior cox / wb / gb). Run through logo_patch.py.
usage: NV_ROOT=<data_root> python3 -I logo_patch.py logo_own.py <src_dir> <out.npz>"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import lightgbm as lgb, nvlib
import autocv as A
from sklearn.model_selection import StratifiedKFold
import os
D = A.Data(os.environ['NV_ROOT']); n = len(D.t); S = [100]
REC = {'cox0': {'feat': 'core0', 'members': ['cox'], 'signs': False, 'prior_mult': 1.0, 'drop_shift': False},
       'coxA': {'feat': 'core0', 'members': ['cox'], 'signs': True, 'prior_mult': 3.0, 'drop_shift': False},
       'coxB': {'members': ['cox'], 'drop_shift': False}, 'coxC': {}, 'coxD': {'kappa': 0.5},
       'coxF': {'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf'], 'flags': False, 'late': 'last29'},
       'coxDE': {'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf']},
       'coxJown': {'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf'], 'extra': ['J_']},
       'coxMown': {'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf'], 'extra': ['J_', 'M_']},
       'DErsf': {'kappa': 0.5, 'members': ['rsf']}}
out = {}
for nm, r in REC.items():
    oof, al = A.run_cv(D, r, S, threads=3); assert not al['exceptions'] and not al['count_mismatch'], al
    out[f'{nm}_real'], out[f'{nm}_sim'] = oof[100][0], oof[100][1]; print(nm, flush=True)
nvlib.PUB_LOGHR['METALOC4'] = .45; nvlib.SIGN_PRIOR['METALOC4'] = 1          # coxL (liver2.py, 12-24)
for m in ('cox', 'wb'):
    oof, al = A.run_cv(D, {'kappa': .5, 'members': [m]}, S, threads=2); assert not al['exceptions']
    out[f'b-{m}_real'], out[f'b-{m}_sim'] = oof[100][0], oof[100][1]
FR, FS = D.frames('mean57'); cols = A.columns(FR, A.recipe({})); Lo = .5 * .45 * FR.METALOC4.fillna(0).values
r = [np.full(n, np.nan), np.full(n, np.nan)]
for tr, va in StratifiedKFold(5, shuffle=True, random_state=100).split(np.arange(n), D.e):
    p = dict(objective=nvlib.lgb_cox_obj(D.t[tr], D.e[tr]), learning_rate=.02, num_leaves=5, min_data_in_leaf=40, feature_fraction=.5,
             bagging_fraction=.8, bagging_freq=1, lambda_l2=10., verbose=-1, seed=0, num_threads=1)
    m = lgb.train(p, lgb.Dataset(FR[cols].values[tr], init_score=Lo[tr]), 250)
    for q, F in enumerate((FR, FS)): r[q][va] = m.predict(F[cols].values[va], raw_score=True) + Lo[va]
out['c-gb_real'], out['c-gb_sim'] = r
np.savez(sys.argv[2], **out); print('done')
