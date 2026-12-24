"""(component R for coxN2; the source dir holds nvlib_n2.py) Paired test of one own feature group on top of coxN's own 4 members (cox, wb, gb, rsf; kappa 0.5, nvlib_n priors).
usage: python3 -I ev.py <src_dir> <data_root> <prefix|ref> <out.json>
Rows: ref (coxN own4), new (+group), shuffled (+group with rows permuted). Seeds 100-102, 5 folds, patient bootstrap 400.
"""
import json, os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
import nvlib_n2 as L

ROOT, PRE, OUT = sys.argv[2], sys.argv[3], sys.argv[4]
S0 = int(os.environ.get('NV_SEED0', '100')); SEEDS = [S0, S0 + 1, S0 + 2]; TH = 2; HERE = os.path.dirname(os.path.abspath(__file__))
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
COUNTS = ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')
rk = lambda v: rankdata(v) / len(v)

base, tabs = L.load_split(ROOT, 'train')
ids = base.set_index('USUBJID').index
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int); n = len(t)
rng = np.random.default_rng(100)                       # same schedule simulation as autocv.Data (sim_seed 100)
jit = dict(zip(base['USUBJID'], rng.integers(-7, 8, len(base))))
stabs = dict(tabs)
for tb in ('QS1', 'QS2'):
    d = tabs[tb].copy(); msk = (d['QSDAY'] >= 57) & (d['QSDAY'] <= 99)
    d.loc[msk, 'QSDAY'] = 56 + d.loc[msk, 'USUBJID'].map(jit).values; stabs[tb] = d
F0 = L.build_features(base, tabs); F0s = L.build_features(base, stabs)
PX = ((F0['ecog_ECOG_first'] <= 1) & (F0['THERAPY4'] == 0) & F0['ecog_n'].notna() & F0['qs_n'].notna()
      & F0['vs_n'].notna()).values
FR = F0.join(L.partB_features(base, tabs, ids)); FS = F0s.join(L.partB_features(base, stabs, ids))
extra = []
if PRE != 'ref':
    for p in PRE.split(','):
        FR = FR.join(L.PARTS[p](base, tabs, ids)); FS = FS.join(L.PARTS[p](base, stabs, ids))
    extra = [c for c in FR.columns if c.startswith(tuple(PRE.split(','))) and FR[c].nunique() > 1]
    print('group', extra, flush=True)


def columns(F):
    core = [c for c in F.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
            and c not in COUNTS and not c.startswith(tuple(L.PARTS))]
    cols = [c for c in core if not c.startswith(L.LONG_PREF)] + L.B_VALUE + L.B_LEVEL
    cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
    return [c for c in cols if c in F.columns] + extra


def fit_predict(Ftr, ttr, etr, Fvas):
    cols = columns(Ftr)
    p = L.Prep().fit(Ftr[cols]); names = p.names()
    pen, sg = L.prior_penalty(names, 0.5, 3.0)
    Xtr = p.transform(Ftr[cols]); m0 = 0.5 * L.pub_prior_mean(names, p.sd)
    mem = {'cox': L.CoxPrior(pen, sg, m0).fit(Xtr, ttr, etr), 'wb': L.WeibullPrior(pen, m0).fit(Xtr, ttr, etr),
           'rsf': L.LogRankForest(300, min_leaf=50, seed=0).fit(Xtr, ttr, etr)}
    prm = dict(objective=L.lgb_cox_obj(ttr, etr), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
               feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=1)
    mem['gb'] = lgb.train(prm, lgb.Dataset(Ftr[cols].values), 250)
    out = []
    for Fva in Fvas:
        X = p.transform(Fva.reindex(columns=cols)); s = np.zeros(len(Fva))
        for k, m in mem.items():
            s = s + rk(m.predict(Fva.reindex(columns=cols).values, raw_score=True) if k == 'gb' else m.predict(X))
        out.append(s)
    return out


FRAMES = {}


def one(job):
    tag, s, tr, va = job
    R, S = FRAMES[tag]
    a, b = fit_predict(R.iloc[tr], t[tr], e[tr], [R.iloc[va], S.iloc[va]])
    return tag, s, va, a, b


def run(tags):
    jobs = [(tg, s, tr, va) for tg in tags for s in SEEDS
            for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)]
    oof = {(tg, s): [np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)] for tg in tags for s in SEEDS}
    with mp.get_context('fork').Pool(TH) as pool:
        for tg, s, va, a, b in pool.imap_unordered(one, jobs):
            o = oof[(tg, s)]; o[0][va] = a; o[1][va] = b; o[2][va] += 1
    for k, o in oof.items():
        assert (o[2] == 1).all() and np.isfinite(o[0]).all() and np.isfinite(o[1]).all(), k
    return {k: (o[0], o[1]) for k, o in oof.items()}


t0 = time.time()
REF = os.path.join(HERE, 'ref_oof.npz' if S0 == 100 else f'ref_oof_{S0}.npz')
if PRE == 'ref':
    FRAMES['ref'] = (FR, FS)
    o = run(['ref'])
    np.savez(REF, **{f'{j}_{s}': o[('ref', s)][j] for s in SEEDS for j in (0, 1)})
    print('ref done', round(time.time() - t0), 's'); sys.exit()
Z = np.load(REF); ref = {s: (Z[f'0_{s}'], Z[f'1_{s}']) for s in SEEDS}
pm = np.random.default_rng(3).permutation(n)
FRAMES['new'] = (FR, FS)
FRAMES['shf'] = tuple(F.assign(**{c: F[c].values[pm] for c in extra}) for F in (FR, FS))
o = run(['new', 'shf'])
print('cv done', round(time.time() - t0), 's', flush=True)
V = {'ref': ref, 'new': {s: o[('new', s)] for s in SEEDS}, 'shuffled': {s: o[('shf', s)] for s in SEEDS}}


class CMat:
    def __init__(self, t, e):
        self.M = ((e[:, None] == 1) & ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0)))).astype(np.float32)
    def K(self, r):
        d = r[:, None] - r[None, :]
        return self.M * ((d > 0) + 0.5 * (d == 0)).astype(np.float32)


CM, CMp = CMat(t, e), CMat(t[PX], e[PX])
W = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=400).astype(np.float32); Wp = W[:, PX]
W = np.vstack([np.ones((1, n), np.float32), W]); Wp = np.vstack([np.ones((1, PX.sum()), np.float32), Wp])


def cb(v, j, C, w, ix):
    """per seed: C under each weight row (row 0 = no resampling)."""
    den = np.einsum('bi,ij,bj->b', w, C.M, w)
    return np.array([np.einsum('bi,ij,bj->b', w, C.K(v[s][j][ix]), w) / den for s in SEEDS])


al = np.ones(n, bool)
B0 = {'obs': cb(V['ref'], 0, CM, W, al), 'P1': cb(V['ref'], 0, CMp, Wp, PX), 'P12': cb(V['ref'], 1, CMp, Wp, PX)}
res = {'group': PRE, 'cols': extra, 'n_PX': int(PX.sum()), 'rows': {}}
for k in ('new', 'shuffled'):
    row = {}
    for q, (j, C, w, ix) in {'obs': (0, CM, W, al), 'P1': (0, CMp, Wp, PX), 'P12': (1, CMp, Wp, PX)}.items():
        D = cb(V[k], j, C, w, ix) - B0[q]
        row[q] = {'d': round(float(D[:, 0].mean()), 4), 'by_seed': [round(float(x), 4) for x in D[:, 0]],
                  'ci': [round(float(x), 4) for x in np.quantile(D[:, 1:].mean(0), [.025, .975])],
                  'C_ref': round(float(B0[q][:, 0].mean()), 4)}
    row['rho'] = round(float(np.mean([spearmanr(V[k][s][0], V['ref'][s][0])[0] for s in SEEDS])), 3)
    res['rows'][k] = row; print(k, json.dumps(row), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
print('total', round(time.time() - t0), 's')
