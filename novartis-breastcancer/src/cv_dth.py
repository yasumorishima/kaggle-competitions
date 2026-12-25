"""(search1225 Q3) Own discrete-time hazard GBDT member: person-period table from the Day 99 landmark, 8 intervals,
LightGBM binary on (features + interval index), risk = cumulative hazard to 730 days after the landmark. Same columns
and folds as coxN2's own 4 members (cv_n3.py). Writes mem_DTH_<S0>.npz (real_/sim_ per seed) into NV_WORK for
cv_n3_eval.py. All design choices fixed before measuring (no tuning).
usage: NV_WORK=<dir> NV_SEED0=100 python3 -I cv_dth.py <src_dir> <data_root>
"""
import os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
import nvlib_n3 as L

ROOT = sys.argv[2]
S0 = int(os.environ.get('NV_SEED0', '100')); SEEDS = [S0, S0 + 1, S0 + 2]; TH = 2
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
COUNTS = ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')
EDGES = np.array([0, 90, 180, 270, 365, 545, 730, 1095, np.inf])      # days after the Day 99 landmark
H730 = 6                                                                 # intervals 0..5 end at 730 days
PRM = dict(objective='binary', learning_rate=0.03, num_leaves=7, min_data_in_leaf=50, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=1)
ROUNDS = 300

base, tabs = L.load_split(ROOT, 'train')
ids = base.set_index('USUBJID').index
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int); n = len(t)
rng = np.random.default_rng(100)                       # same schedule simulation as autocv / cv_n3 (sim_seed 100)
jit = dict(zip(base['USUBJID'], rng.integers(-7, 8, len(base))))
stabs = dict(tabs)
for tb in ('QS1', 'QS2'):
    d = tabs[tb].copy(); msk = (d['QSDAY'] >= 57) & (d['QSDAY'] <= 99)
    d.loc[msk, 'QSDAY'] = 56 + d.loc[msk, 'USUBJID'].map(jit).values; stabs[tb] = d
F0 = L.build_features(base, tabs); F0s = L.build_features(base, stabs)
FR = F0.join(L.partB_features(base, tabs, ids)); FS = F0s.join(L.partB_features(base, stabs, ids))
FR = FR.join(L.partR_features(base, tabs, ids)); FS = FS.join(L.partR_features(base, stabs, ids))
rcols = [c for c in FR.columns if c.startswith('R_') and FR[c].nunique() > 1]


def columns(F):                                        # identical to cv_n3.columns (coxN2's own members)
    core = [c for c in F.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
            and c not in COUNTS and not c.startswith(tuple(L.PARTS))]
    cols = [c for c in core if not c.startswith(L.LONG_PREF)] + L.B_VALUE + L.B_LEVEL
    cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
    return [c for c in cols if c in F.columns] + rcols


COLS = columns(FR)


def person_period(X, tt, ee):
    d = tt - 99.0
    p, k = np.where(d[:, None] > EDGES[None, :-1])
    y = ((d[p] <= EDGES[k + 1]) & (ee[p] == 1)).astype(int)
    return np.column_stack([X[p], k.astype(float)]), y


def risk(model, X):
    out = np.zeros(len(X))
    for k in range(H730):
        h = model.predict(np.column_stack([X, np.full(len(X), float(k))]))
        out += -np.log(np.clip(1 - h, 1e-6, 1))
    return out


def one(job):
    s, tr, va = job
    Xtr = FR.iloc[tr][COLS].values.astype(float)
    Xp, y = person_period(Xtr, t[tr], e[tr])
    m = lgb.train(PRM, lgb.Dataset(Xp, y), ROUNDS)
    return s, va, risk(m, FR.iloc[va][COLS].values.astype(float)), risk(m, FS.iloc[va][COLS].values.astype(float))


if __name__ == '__main__':
    t0 = time.time()
    jobs = [(s, tr, va) for s in SEEDS for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)]
    oof = {s: [np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)] for s in SEEDS}
    with mp.get_context('fork').Pool(TH) as pool:
        for s, va, a, b in pool.imap_unordered(one, jobs):
            oof[s][0][va] = a; oof[s][1][va] = b; oof[s][2][va] += 1
    for s, o in oof.items():
        assert (o[2] == 1).all() and np.isfinite(o[0]).all() and np.isfinite(o[1]).all(), s
    from nvlib import cindex
    print('cols', len(COLS), 'single-member obs C', [round(cindex(t, e, oof[s][0]), 4) for s in SEEDS])
    np.savez(os.path.join(os.environ['NV_WORK'], f'mem_DTH_{S0}.npz'),
             **{f'{k}_{s}': oof[s][j] for s in SEEDS for j, k in ((0, 'real'), (1, 'sim'))})
    print('done', round(time.time() - t0), 's')
