"""(search1225 Q4) coxN2's own 4 members (cox, wb, gb, rsf; kappa 0.5; group R in) WITHOUT any on-treatment record:
component-B change values and late levels dropped (baseline levels in [-45, 14] kept). Candidate for the trial rows only.
Writes own_dropB_<S0>.npz (0_/1_ per seed = real / simulated schedule) for cv_n3_eval.py (NV_OWNQ).
usage: NV_WORK=<dir> NV_SEED0=100 python3 -I cv_dropb.py <src_dir> <data_root>
"""
import os, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np, multiprocessing as mp
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import cv_dth as D                       # same frames, columns and folds as coxN2's own members
L = D.L
rk = lambda v: rankdata(v) / len(v)
COLS = [c for c in D.COLS if not (c in L.B_VALUE or (c.startswith('B_') and c.endswith('_late')))]


def one(job):
    s, tr, va = job
    Ftr = D.FR.iloc[tr]; ttr, etr = D.t[tr], D.e[tr]
    p = L.Prep().fit(Ftr[COLS]); names = p.names(); pen, sg = L.prior_penalty(names, 0.5, 3.0)
    Xtr = p.transform(Ftr[COLS]); m0 = 0.5 * L.pub_prior_mean(names, p.sd)
    mem = {'cox': L.CoxPrior(pen, sg, m0).fit(Xtr, ttr, etr), 'wb': L.WeibullPrior(pen, m0).fit(Xtr, ttr, etr),
           'rsf': L.LogRankForest(300, min_leaf=50, seed=0).fit(Xtr, ttr, etr)}
    prm = dict(objective=L.lgb_cox_obj(ttr, etr), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
               feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=1)
    mem['gb'] = lgb.train(prm, lgb.Dataset(Ftr[COLS].values), 250)
    out = []
    for F in (D.FR.iloc[va], D.FS.iloc[va]):
        X = p.transform(F.reindex(columns=COLS)); sc = np.zeros(len(va))
        for k, m in mem.items():
            sc += rk(m.predict(F.reindex(columns=COLS).values, raw_score=True) if k == 'gb' else m.predict(X))
        out.append(sc)
    return s, va, out[0], out[1]


if __name__ == '__main__':
    t0 = time.time(); n = D.n
    print('cols', len(D.COLS), '->', len(COLS), flush=True)
    jobs = [(s, tr, va) for s in D.SEEDS for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), D.e)]
    oof = {s: [np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)] for s in D.SEEDS}
    with mp.get_context('fork').Pool(2) as pool:
        for s, va, a, b in pool.imap_unordered(one, jobs):
            oof[s][0][va] = a; oof[s][1][va] = b; oof[s][2][va] += 1
    for s, o in oof.items():
        assert (o[2] == 1).all() and np.isfinite(o[0]).all(), s
    np.savez(os.path.join(os.environ['NV_WORK'], f'own_dropB_{D.S0}.npz'), **{f'{j}_{s}': oof[s][j] for s in D.SEEDS for j in (0, 1)})
    print('done', round(time.time() - t0), 's')
