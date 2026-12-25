"""Component WS (12-26): within-therapy-group centring of the input columns for coxN's own 4 members.
Every numeric input column is centred on the mean of the patient's therapy group (premenopausal / postmenopausal +
fulvestrant / the rest), computed from feature rows only (no outcomes: in the kernel training + test rows, here all
training rows), raw units kept so the published priors stay on their scale; two group indicators carry the group main
effects. The members then learn effects from the variation inside the groups (age inside menopausal status, line of
therapy inside the partner drug) instead of from the differences between the groups, which differ between the
registry and the trial arms. Group sizes in the trial half are about equal thirds.
Writes the OOF of the 4-member rank sum (keys 0_s real, 1_s simulated schedule) for val_pair2.py (NV_OWNREP).
usage: [NV_WS_SHUF=1] python3 -I cv_ws.py <src_dir> <data_root> <out.npz> [seed0=100]
NV_WS_SHUF=1: control, the group labels are permuted over patients (same group sizes) before centring."""
import os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import nvlib_n2 as L
from grpmem import groups_of

ROOT, OUT = sys.argv[2], sys.argv[3]
S0 = int(sys.argv[4]) if len(sys.argv) > 4 else 100; SEEDS = [S0, S0 + 1, S0 + 2]; TH = 2
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
COUNTS = ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')
rk = lambda v: rankdata(v) / len(v)


def group_centre(F, g, pool_F, pool_g):
    """F - mean of F's column in the row's group (means from pool rows, NaN ignored); adds grp_pre / grp_fulv."""
    F = F.copy(); num = [c for c in F.columns if pd.api.types.is_numeric_dtype(F[c])]
    for k in np.unique(pool_g):
        mu = pool_F.loc[pool_g == k, num].mean()
        q = g == k
        F.loc[q, num] = F.loc[q, num] - mu.values
    F['grp_pre'] = (g == 0).astype(float); F['grp_fulv'] = (g == 1).astype(float)
    return F


def columns(F):
    core = [c for c in F.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
            and c not in COUNTS and not c.startswith(tuple(L.PARTS))]
    cols = [c for c in core if not c.startswith(L.LONG_PREF)] + L.B_VALUE + L.B_LEVEL
    cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
    return [c for c in cols if c in F.columns]


BAG = int(os.environ.get('NV_BAG', '1'))      # component BAG: GBDT and forest averaged over BAG seeds (variance only)
SO = 1000 * int(os.environ.get('NV_SEEDOFF', '0'))   # noise check: another set of member seeds


class _Avg:
    def __init__(self, ms): self.ms = ms
    def predict(self, X, **k): return np.mean([m.predict(X, **k) for m in self.ms], 0)


def own4(Ftr, ttr, etr, Fvas, cols):
    p = L.Prep().fit(Ftr[cols]); names = p.names()
    pen, sg = L.prior_penalty(names, 0.5, 3.0)
    Xtr = p.transform(Ftr[cols]); m0 = 0.5 * L.pub_prior_mean(names, p.sd)
    mem = {'cox': L.CoxPrior(pen, sg, m0).fit(Xtr, ttr, etr), 'wb': L.WeibullPrior(pen, m0).fit(Xtr, ttr, etr),
           'rsf': _Avg([L.LogRankForest(300, min_leaf=50, seed=SO + q).fit(Xtr, ttr, etr) for q in range(BAG)])}
    prm = dict(objective=L.lgb_cox_obj(ttr, etr), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
               feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=1)
    mem['gb'] = _Avg([lgb.train(dict(prm, seed=SO + q), lgb.Dataset(Ftr[cols].values), 250) for q in range(BAG)])
    out = []
    for Fva in Fvas:
        X = p.transform(Fva.reindex(columns=cols)); s = np.zeros(len(Fva))
        for k, m in mem.items():
            s = s + rk(m.predict(Fva.reindex(columns=cols).values, raw_score=True) if k == 'gb' else m.predict(X))
        out.append(s)
    return out


if __name__ == '__main__':
    base, tabs = L.load_split(ROOT, 'train')
    ids = base.set_index('USUBJID').index
    t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int); n = len(t)
    rng = np.random.default_rng(100)                       # same schedule simulation as autocv.Data (sim_seed 100)
    jit = dict(zip(base['USUBJID'], rng.integers(-7, 8, len(base))))
    stabs = dict(tabs)
    for tb in ('QS1', 'QS2'):
        d = tabs[tb].copy(); msk = (d['QSDAY'] >= 57) & (d['QSDAY'] <= 99)
        d.loc[msk, 'QSDAY'] = 56 + d.loc[msk, 'USUBJID'].map(jit).values; stabs[tb] = d
    FR = L.build_features(base, tabs).join(L.partB_features(base, tabs, ids))
    FS = L.build_features(base, stabs).join(L.partB_features(base, stabs, ids))
    cols0 = columns(FR)
    g = groups_of(base['MENOSTAT'].values, base['THERAPY1'].values)
    if os.environ.get('NV_WS_SHUF') == '1':
        g = g[np.random.default_rng(int(os.environ.get('NV_WS_PERM', '7'))).permutation(n)]
    if os.environ.get('NV_WS_OFF') == '1':                 # check: no centring must reproduce coxN's own-4 OOF
        FRc, FSc = FR[cols0], FS[cols0]
    else:
        FRc = group_centre(FR[cols0], g, FR[cols0], g); FSc = group_centre(FS[cols0], g, FR[cols0], g)
    cols = [c for c in FRc.columns if FRc[c].nunique(dropna=True) > 1]
    print('cols', len(cols0), '->', len(cols), flush=True)

    def one(job):
        s, tr, va = job
        a, b = own4(FRc.iloc[tr], t[tr], e[tr], [FRc.iloc[va], FSc.iloc[va]], cols)
        return s, va, a, b

    t0 = time.time()
    jobs = [(s, tr, va) for s in SEEDS for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)]
    oof = {s: [np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)] for s in SEEDS}
    with mp.get_context('fork').Pool(TH) as pool:
        for s, va, a, b in pool.imap_unordered(one, jobs):
            o = oof[s]; o[0][va] = a; o[1][va] = b; o[2][va] += 1
    for s, o in oof.items():
        assert (o[2] == 1).all() and np.isfinite(o[0]).all() and np.isfinite(o[1]).all(), s
    np.savez(OUT, **{f'{j}_{s}': oof[s][j] for s in SEEDS for j in (0, 1)})
    print('done', round(time.time() - t0), 's')
