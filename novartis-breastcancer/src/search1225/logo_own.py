"""(12-25 val) LOGO-3 predictions of the autocv-recipe own parts of the submitted versions (cox0, coxA, coxB, coxC, coxD,
coxF, coxDE own 4, coxDE's forest). The parts that used a guessed meaning of masked columns (J, M, L) were removed on
12-27 (host answer t771591). Run through logo_patch.py.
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
np.savez(sys.argv[2], **out); print('done')
