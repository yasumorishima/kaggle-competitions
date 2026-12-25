"""(component PL) OOF of the linear smoothed-concordance member (pairlin.PairLinear) on coxN2's own-member columns (group R in,
kappa 0.5 nvlib_n priors, A5 penalties), plus the plain linear CoxPrior on the same folds (for the 'replace' row).
usage: NV_WORK=<dir> NV_SEED0=100 [NV_LAM=<fixed>] python3 -I cv_gam.py <src_dir> <data_root>
Writes mem_PL_<S0>.npz (PL risk) and mem_LIN_<S0>.npz (linear Cox risk), keys real_<s>, sim_<s>, and mult_PL_<S0>.json.
Folds: StratifiedKFold(5, shuffle, seed) on PROGRESS, seeds S0..S0+2 (same as cv_n3 / cv_n3_eval). Validation targets
are never used for fitting; the penalty multiplier is chosen by inner 3-fold C on the training fold only."""
import json, os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np
from sklearn.model_selection import StratifiedKFold
import nvlib_n2 as L
from pairlin import PairLinear

ROOT = sys.argv[2]
S0 = int(os.environ.get('NV_SEED0', '100')); SEEDS = [S0, S0 + 1, S0 + 2]; TH = int(os.environ.get('NV_TH', '4'))
LAM = float(os.environ['NV_LAM']) if os.environ.get('NV_LAM') else None
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
COUNTS = ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')
base, tabs = L.load_split(ROOT, 'train')
ids = base.set_index('USUBJID').index
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int); n = len(t)
rng = np.random.default_rng(100)                       # same schedule simulation as autocv.Data / cv_n3 (sim_seed 100)
jit = dict(zip(base['USUBJID'], rng.integers(-7, 8, len(base))))
stabs = dict(tabs)
for tb in ('QS1', 'QS2'):
    d = tabs[tb].copy(); msk = (d['QSDAY'] >= 57) & (d['QSDAY'] <= 99)
    d.loc[msk, 'QSDAY'] = 56 + d.loc[msk, 'USUBJID'].map(jit).values; stabs[tb] = d
F0 = L.build_features(base, tabs); F0s = L.build_features(base, stabs)
FR = F0.join(L.partB_features(base, tabs, ids)).join(L.partR_features(base, tabs, ids))
FS = F0s.join(L.partB_features(base, stabs, ids)).join(L.partR_features(base, stabs, ids))
rcols = [c for c in FR.columns if c.startswith('R_') and FR[c].nunique() > 1]


def columns(F):                                        # identical to cv_n3.columns / predict_coxN2 own members
    core = [c for c in F.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
            and c not in COUNTS and not c.startswith('R_')]
    cols = [c for c in core if not c.startswith(L.LONG_PREF)] + L.B_VALUE + L.B_LEVEL
    cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
    return [c for c in cols if c in F.columns] + rcols


def one(job):
    s, tr, va = job
    cols = columns(FR)
    p = L.Prep().fit(FR.iloc[tr][cols]); names = p.names()
    pen, sg = L.prior_penalty(names, 0.5, 3.0); m0 = 0.5 * L.pub_prior_mean(names, p.sd)
    Xtr = p.transform(FR.iloc[tr][cols])
    Xre = p.transform(FR.iloc[va].reindex(columns=cols)); Xsi = p.transform(FS.iloc[va].reindex(columns=cols))
    g = PairLinear(pen, sg, m0, cox_cls=L.CoxPrior, mult=LAM, seed=s).fit(Xtr, t[tr], e[tr])
    lin = L.CoxPrior(pen, sg, m0).fit(Xtr, t[tr], e[tr])
    return s, va, g.predict(Xre), g.predict(Xsi), lin.predict(Xre), lin.predict(Xsi), g.mult_, 0, getattr(g, 'inner', {})


t0 = time.time()
jobs = [(s, tr, va) for s in SEEDS for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)]
oz = {s: [np.full(n, np.nan) for _ in range(4)] + [np.zeros(n, int)] for s in SEEDS}; lams = []
with mp.get_context('fork').Pool(TH) as pool:
    for s, va, a, b, c, d, lam, nt, inner in pool.imap_unordered(one, jobs):
        o = oz[s]; o[0][va], o[1][va], o[2][va], o[3][va] = a, b, c, d; o[4][va] += 1
        lams.append({'seed': s, 'lam': lam, 'n_spline_cols': nt, 'inner_C': inner}); print(lams[-1], flush=True)
for s, o in oz.items():
    assert (o[4] == 1).all() and all(np.isfinite(x).all() for x in o[:4]), s
W = os.environ['NV_WORK']
np.savez(f'{W}/mem_PL_{S0}.npz', **{f'{k}_{s}': oz[s][j] for s in SEEDS for j, k in ((0, 'real'), (1, 'sim'))})
np.savez(f'{W}/mem_LIN_{S0}.npz', **{f'{k}_{s}': oz[s][j] for s in SEEDS for j, k in ((2, 'real'), (3, 'sim'))})
json.dump(lams, open(f'{W}/mult_PL_{S0}.json', 'w'), indent=1)
C = {s: (L.cindex(t, e, oz[s][0]), L.cindex(t, e, oz[s][2])) for s in SEEDS}
print('alone C (PL, linear Cox):', {s: tuple(round(x, 4) for x in v) for s, v in C.items()}, round(time.time() - t0), 's')
