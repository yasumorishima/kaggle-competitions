# ---------------------------------------------------------------- coxK: coxG + component K (TabPFN on the IPCW 12-month outcome)
# Component K: a second TabPFN v2 regressor (same weights, same 75 columns) on the inverse-probability-of-censoring-weighted
# 12-month outcome Y* = 1{progression by day TAU_K} / G(T-), G = Kaplan-Meier of the censoring times of the TRAINING rows
# (floored at 0.05). E[Y*|x] = P(progression by 12 months | x) under independent censoring; censored-before-TAU_K rows get 0.
# Risk = prediction. Joins the rank average with weight K_W = 2 (fixed before scoring, like the RMST member).
# Paired 5-fold x 3 seeds (100-102) vs coxG: obs +0.0024 [-0.0008, +0.0056], P12 +0.0027 [-0.0012, +0.0068]; every seed
#   positive (+0.0025/+0.0020/+0.0027); shuffled control -0.0038. Not significant on its own (4 versions tried).
TAU_K, K_W = 365.0, 2.0


def km_censor(t, e):
    o = np.argsort(t, kind='stable'); ts = t[o]; c = (1 - e[o]).astype(float); u, first = np.unique(ts, return_index=True)
    risk = len(ts) - first; d = np.add.reduceat(c, first); S = np.cumprod(1 - d / risk); Sm = np.r_[1.0, S[:-1]]
    return lambda s: Sm[np.searchsorted(u, s, 'left').clip(0, len(u) - 1)]


def ipcw_y(t, e, tau):
    G = km_censor(t, e); y = np.zeros(len(t)); m = (e == 1) & (t <= tau); y[m] = 1 / np.maximum(G(t[m]), 0.05)
    return y


def tabk_risk(Xtr, ttr, etr, Xvas, weights_dir, tau, n_est=8, seed=0):
    from tabpfn import TabPFNRegressor
    y = ipcw_y(np.asarray(ttr, float), np.asarray(etr, int), tau)
    m = TabPFNRegressor(model_path=os.path.join(weights_dir, 'tabpfn-v2-regressor.ckpt'), n_estimators=n_est,
                        random_state=seed, device='cpu', ignore_pretraining_limits=True)
    m.fit(np.asarray(Xtr, np.float32), y)
    return [np.asarray(m.predict(np.asarray(X, np.float32), output_type='mean')) for X in Xvas]


# ---------------------------------------------------------------- coxG part: coxDE (4 own members) + component G
# Component G = TabPFN v2 (pretrained weights used as a component; "Built with PriorLabs-TabPFN", Prior Labs License 1.1)
# regressing our own jackknife pseudo-values of the restricted mean PFS (tabmember.py). It joins the rank average with
# weight TAB_W. If it fails or returns a non-finite value the kernel stops: a silent fall-back would resubmit coxDE.
TAB_W = 2.0
import glob, os, subprocess, sys
_w = sorted(glob.glob('/kaggle/input/**/tabpfn-2.2.1-*.whl', recursive=True))
if _w:
    WD = os.path.dirname(_w[0])
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps'] + glob.glob(WD + '/*.whl'), check=True)
else:
    WD = os.environ['NV_TABPFN']
KAPPA = 0.5
import glob, os, warnings
import lightgbm as lgb
from scipy.stats import rankdata
warnings.filterwarnings('ignore')
cands = glob.glob('/kaggle/input/**/train.csv', recursive=True)
ROOT = os.path.dirname(cands[0]) if cands else os.environ.get('NV_ROOT', '.')
print('data root', ROOT)
tr_base, tr_tabs = load_split(ROOT, 'train')
te_base, te_tabs = load_split(ROOT, 'test')
Ftr = build_features(tr_base, tr_tabs)
Fte = build_features(te_base, te_tabs)
Ftr = Ftr.join(partB_features(tr_base, tr_tabs, Ftr.index))
Fte = Fte.join(partB_features(te_base, te_tabs, Fte.index))
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in Ftr.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
t = tr_base['PROGRESSDAY'].values.astype(float); e = tr_base['PROGRESS'].values.astype(int)
p = Prep().fit(Ftr[cols])
pen, sg = prior_penalty(p.names(), 0.5, 3.0)
Xtr, Xte = p.transform(Ftr[cols]), p.transform(Fte.reindex(columns=cols))
m0 = KAPPA * pub_prior_mean(p.names(), p.sd)
cox = CoxPrior(pen, sg, m0).fit(Xtr, t, e)
wb = WeibullPrior(pen, m0).fit(Xtr, t, e)
rsf = LogRankForest(300, min_leaf=50, seed=0).fit(Xtr, t, e)
params = dict(objective=lgb_cox_obj(t, e), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1,
              seed=0, num_threads=4)
gb = lgb.train(params, lgb.Dataset(Ftr[cols].values), num_boost_round=250)
rk = lambda v: rankdata(v) / len(v)
import time, sklearn, torch
print('sklearn', sklearn.__version__, 'torch', torch.__version__, 'cpus', os.cpu_count(), flush=True)
t0 = time.time()
tab_te, = tab_risk(Ftr[cols].values, t, e, [Fte.reindex(columns=cols).values], WD)
assert np.isfinite(tab_te).all() and (len(tab_te) < 3 or np.std(tab_te) > 0)
print('tabpfn scored', len(tab_te), 'patients in', round(time.time() - t0), 's', flush=True)
t0 = time.time()
k_te, = tabk_risk(Ftr[cols].values, t, e, [Fte.reindex(columns=cols).values], WD, TAU_K)
assert np.isfinite(k_te).all() and (len(k_te) < 3 or np.std(k_te) > 0)
print('component K scored', len(k_te), 'patients in', round(time.time() - t0), 's', flush=True)
def blend(X, Fr):
    return rk(cox.predict(X)) + rk(wb.predict(X)) + rk(gb.predict(Fr.values, raw_score=True)) + rk(rsf.predict(X))
print('n cols', len(cols), 'train C (in-sample)', round(cindex(t, e, blend(Xtr, Ftr[cols])), 4))
# rank within each STUDYTYPE is all that is scored; ranks over the whole test set keep the within-stratum order
pred = blend(Xte, Fte.reindex(columns=cols)) + TAB_W * rk(tab_te) + K_W * rk(k_te)
pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
sub = pd.DataFrame({'USUBJID': Fte.index.values, 'prediction': pred})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
