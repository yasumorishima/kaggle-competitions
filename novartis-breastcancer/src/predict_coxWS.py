# ---------------------------------------------------------------- coxN: coxG with no meaning assigned to masked columns
# Same members, columns and weights as coxG. Built on nvlib_n.py: published priors only on columns whose meaning the data
# description states; masked columns (METALOC*, RECSTATUS*, PTMEDNAM classes, AE codes) are plain numbered inputs, no prior.
# Component G = TabPFN v2 (pretrained weights used as a component; "Built with PriorLabs-TabPFN", Prior Labs License 1.1)
# regressing our own jackknife pseudo-values of the restricted mean PFS (tabmember.py). It joins the rank average with
# weight TAB_W. If it fails or returns a non-finite value the kernel stops: a silent fall-back would resubmit coxDE.
# ---------------------------------------------------------------- coxWS: coxN + component WS (within-therapy-group centring)
# 12-26: the therapy-group-weighted validation (w_equal_thirds) and leave-one-therapy-group-out (LOGO) matched our 16
# public-LB orders best. Component WS (cv_ws.py, all own code): before coxN's own 4 members (Cox, Weibull, GBDT, forest)
# are fitted, every input column is centred on the mean of the patient's therapy group (premenopausal MENOSTAT==1 /
# postmenopausal + fulvestrant THERAPY1==1 / the rest; means from the training rows' features, raw units kept so the
# published priors keep their scale) and two group indicators carry the group main effects. The members then learn the
# effects inside the groups instead of from the differences between them (the trial half has the groups in about equal
# thirds, the registry 10/20/70%). The TabPFN member keeps the uncentred columns. Everything else is coxN unchanged.
def groups_of(meno, ther1):
    meno = np.asarray(meno, float); ther1 = np.asarray(ther1, float)
    pre = meno == 1; fulv = (~pre) & (ther1 == 1)
    return np.where(pre, 0, np.where(fulv, 1, 2))


def group_centre(F, g, pool_F, pool_g):
    F = F.copy(); num = [c for c in F.columns if pd.api.types.is_numeric_dtype(F[c])]
    for k in np.unique(pool_g):
        mu = pool_F.loc[pool_g == k, num].mean()
        q = g == k
        F.loc[q, num] = F.loc[q, num] - mu.values
    F['grp_pre'] = (g == 0).astype(float); F['grp_fulv'] = (g == 1).astype(float)
    return F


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
assert (Ftr.index.values == tr_base['USUBJID'].values).all()
_tb, _eb = tr_base.set_index('USUBJID'), te_base.set_index('USUBJID')
g_tr = groups_of(_tb.loc[Ftr.index, 'MENOSTAT'].values, _tb.loc[Ftr.index, 'THERAPY1'].values)
g_te = groups_of(_eb.loc[Fte.index, 'MENOSTAT'].values, _eb.loc[Fte.index, 'THERAPY1'].values)
print('therapy groups train', np.bincount(g_tr, minlength=3), 'test', np.bincount(g_te, minlength=3), flush=True)
Ctr = group_centre(Ftr[cols], g_tr, Ftr[cols], g_tr)
Cte = group_centre(Fte.reindex(columns=cols), g_te, Ftr[cols], g_tr)
ccols = [c for c in Ctr.columns if Ctr[c].nunique(dropna=True) > 1]
print('centred columns', len(cols), '->', len(ccols), flush=True)
p = Prep().fit(Ctr[ccols])
pen, sg = prior_penalty(p.names(), 0.5, 3.0)
Xtr, Xte = p.transform(Ctr[ccols]), p.transform(Cte[ccols])
m0 = KAPPA * pub_prior_mean(p.names(), p.sd)
cox = CoxPrior(pen, sg, m0).fit(Xtr, t, e)
wb = WeibullPrior(pen, m0).fit(Xtr, t, e)
rsf = LogRankForest(300, min_leaf=50, seed=0).fit(Xtr, t, e)
params = dict(objective=lgb_cox_obj(t, e), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1,
              seed=0, num_threads=4)
gb = lgb.train(params, lgb.Dataset(Ctr[ccols].values), num_boost_round=250)
rk = lambda v: rankdata(v) / len(v)
import time, sklearn, torch
print('sklearn', sklearn.__version__, 'torch', torch.__version__, 'cpus', os.cpu_count(), flush=True)
t0 = time.time()
tab_te, = tab_risk(Ftr[cols].values, t, e, [Fte.reindex(columns=cols).values], WD)
assert np.isfinite(tab_te).all() and (len(tab_te) < 3 or np.std(tab_te) > 0)
print('tabpfn scored', len(tab_te), 'patients in', round(time.time() - t0), 's', flush=True)
def blend(X, Fr):
    return rk(cox.predict(X)) + rk(wb.predict(X)) + rk(gb.predict(Fr.values, raw_score=True)) + rk(rsf.predict(X))
print('n cols', len(ccols), 'train C (in-sample)', round(cindex(t, e, blend(Xtr, Ctr[ccols])), 4))
# rank within each STUDYTYPE is all that is scored; ranks over the whole test set keep the within-stratum order
pred = blend(Xte, Cte[ccols]) + TAB_W * rk(tab_te)
pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
sub = pd.DataFrame({'USUBJID': Fte.index.values, 'prediction': pred})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
