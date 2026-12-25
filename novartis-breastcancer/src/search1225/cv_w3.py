"""(12-25 val) Component W3: covariate-shift weights on the training patients. The hidden trial layer mixes three
therapy groups in about equal shares (MONALEESA-2 postmenopausal + AI, -3 fulvestrant, -7 premenopausal), while training
is 70% AI / 20% fulvestrant / 10% premenopausal. Each training patient gets w = n_tr / (3 * n_group,tr) (mean 1,
computed in the training fold; fixed before measuring, no tempering) in all of coxN's own 4 members: weighted prior Cox
(CoxW), weighted prior Weibull (WeibullW), GBDT with the weighted Cox objective, and the log-rank forest with a weighted
bootstrap. TabPFN unchanged. Control W3ctl: the same weights permuted over the training patients.
usage: NV_WORK=<dir> python3 -I cv_w3.py <src_dir> <data_root>   -> own_W3_100.npz, own_W3ctl_100.npz, own_W1_100.npz
(W1 = all weights 1 through the weighted code path; must reproduce coxN's own 4 = sanity check)"""
import os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings('ignore'); sys.path.insert(0, sys.argv[1])
import numpy as np, lightgbm as lgb
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import nvlib_n2 as L
ROOT = sys.argv[2]; SEEDS = [100, 101, 102]; TH = int(os.environ.get('NV_TH', '3'))
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
COUNTS = ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')
rk = lambda v: rankdata(v) / len(v)
base, tabs = L.load_split(ROOT, 'train'); ids = base.set_index('USUBJID').index
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int); n = len(t)
rng = np.random.default_rng(100); jit = dict(zip(base['USUBJID'], rng.integers(-7, 8, len(base)))); stabs = dict(tabs)
for tb in ('QS1', 'QS2'):
    d = tabs[tb].copy(); msk = (d['QSDAY'] >= 57) & (d['QSDAY'] <= 99)
    d.loc[msk, 'QSDAY'] = 56 + d.loc[msk, 'USUBJID'].map(jit).values; stabs[tb] = d
FR = L.build_features(base, tabs).join(L.partB_features(base, tabs, ids))
FS = L.build_features(base, stabs).join(L.partB_features(base, stabs, ids))
pre = (base['MENOSTAT'] == 1).values; fulv = (~pre) & (base['THERAPY1'] == 1).values; GRP = np.where(pre, 0, np.where(fulv, 1, 2))
def columns(F):                                   # = cv_n2.columns with no extra group (coxN's own 4)
    core = [c for c in F.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
            and c not in COUNTS and not c.startswith(tuple(L.PARTS))]
    cols = [c for c in core if not c.startswith(L.LONG_PREF)] + L.B_VALUE + L.B_LEVEL
    cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
    return [c for c in cols if c in F.columns]
class WForest(L.LogRankForest):
    def __init__(self, w, **k):
        super().__init__(**k); self.w = np.asarray(w, float)
    def fit(self, X, t, e):
        r = np.random.default_rng(self.seed); t = np.asarray(t, float); e = np.asarray(e, float)
        self.grid = np.unique(t[e == 1]); n_ = len(t); self.trees = []; p = self.w / self.w.sum()
        for _ in range(self.n_trees):
            b = r.choice(n_, n_, p=p); self.trees.append(self._build(X[b], t[b], e[b], r))
        return self
def group_w(g):
    w = np.zeros(len(g))
    for k in range(3):
        m = g == k; w[m] = len(g) / (3.0 * max(m.sum(), 1))
    return w / w.mean()
def fit_predict(Ftr, ttr, etr, Fvas, w):
    cols = columns(Ftr); p = L.Prep().fit(Ftr[cols]); names = p.names()
    pen, sg = L.prior_penalty(names, 0.5, 3.0); Xtr = p.transform(Ftr[cols]); m0 = 0.5 * L.pub_prior_mean(names, p.sd)
    wb0 = L.WeibullAFT(pen).fit(Xtr, ttr, etr)               # sigma for the prior centre, as WeibullPrior's first fit
    mem = {'cox': L.CoxW(pen, sg, m0, w=w).fit(Xtr, ttr, etr), 'wb': L.WeibullW(pen, -m0 * wb0.sigma, w=w).fit(Xtr, ttr, etr),
           'rsf': WForest(w, n_trees=300, min_leaf=50, seed=0).fit(Xtr, ttr, etr)}
    prm = dict(objective=L.lgb_wcox_obj(ttr, etr, w=w), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
               feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=1)
    mem['gb'] = lgb.train(prm, lgb.Dataset(Ftr[cols].values), 250)
    out = []
    for Fva in Fvas:
        X = p.transform(Fva.reindex(columns=cols)); s = np.zeros(len(Fva))
        for k, m in mem.items():
            s = s + rk(m.predict(Fva.reindex(columns=cols).values, raw_score=True) if k == 'gb' else m.predict(X))
        out.append(s)
    return out
def one(job):
    tag, s, tr, va = job
    w = group_w(GRP[tr])
    if tag == 'W3ctl': w = w[np.random.default_rng(7 + s).permutation(len(w))]
    if tag == 'W1': w = np.ones(len(tr))
    a, b = fit_predict(FR.iloc[tr], t[tr], e[tr], [FR.iloc[va], FS.iloc[va]], w)
    return tag, s, va, a, b
if __name__ == '__main__':
    TAGS = os.environ.get('NV_TAGS', 'W3,W3ctl,W1').split(','); t0 = time.time()
    jobs = [(tg, s, tr, va) for tg in TAGS for s in SEEDS for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)]
    oof = {(tg, s): [np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)] for tg in TAGS for s in SEEDS}
    with mp.get_context('fork').Pool(TH) as pool:
        for tg, s, va, a, b in pool.imap_unordered(one, jobs):
            o = oof[(tg, s)]; o[0][va] = a; o[1][va] = b; o[2][va] += 1
    for k, o in oof.items():
        assert (o[2] == 1).all() and np.isfinite(o[0]).all(), k
    for tg in TAGS:
        np.savez(os.path.join(os.environ['NV_WORK'], f'own_{tg}_100.npz'), **{f'{j}_{s}': oof[(tg, s)][j] for s in SEEDS for j in (0, 1)})
    print('done', TAGS, round(time.time() - t0), 's')
