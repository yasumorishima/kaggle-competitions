# ---------------------------------------------------------------- coxS: one version per scored stratum. The score is
# 0.5 C(STUDYTYPE=1) + 0.5 C(STUDYTYPE=2), so ranks never compare across strata. Observational patients (2) get coxM's
# prediction (components J + M, measured on observational patients), trial patients (1) get coxG's.
# ---------------------------------------------------------------- coxM: coxJ + component M (metastatic-site pattern;
# nvlib.partM_features) in the four own members. Text below is coxJ's.
# ---------------------------------------------------------------- coxJ: coxG + component J (the prior-treatment course:
# endocrine resistance by the ESO-ESMO ABC definition, lines, gaps, palliative radiotherapy; nvlib.partJ_features) in the
# four own members only: the TabPFN member keeps coxG's 75 columns (22 more columns made it slightly worse on both seed sets). Text below is coxG's.
# ---------------------------------------------------------------- coxG: coxDE (4 own members) + component G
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
Ftr, Fte = Ftr.join(partJ_features(tr_base, tr_tabs, Ftr.index)), Fte.join(partJ_features(te_base, te_tabs, Fte.index))
Ftr, Fte = Ftr.join(partM_features(Ftr)), Fte.join(partM_features(Fte))
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in Ftr.columns if not c.startswith(AE_PREF) and not c.startswith(('B_', 'J_', 'M_')) and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
J = [c for c in Ftr.columns if c.startswith(('J_', 'M_')) and Ftr[c].nunique() > 1]
cols_tab = list(cols); cols = cols + J; print('component J + M columns', len(J))
t = tr_base['PROGRESSDAY'].values.astype(float); e = tr_base['PROGRESS'].values.astype(int)
rk = lambda v: rankdata(v) / len(v)
def own4(cs):
    """rank sum of the four own members fitted on the columns cs, for the test rows"""
    p = Prep().fit(Ftr[cs]); pen, sg = prior_penalty(p.names(), 0.5, 3.0); m0 = KAPPA * pub_prior_mean(p.names(), p.sd)
    X, Xt, Ft = p.transform(Ftr[cs]), p.transform(Fte.reindex(columns=cs)), Fte.reindex(columns=cs).values
    params = dict(objective=lgb_cox_obj(t, e), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=4)
    gb = lgb.train(params, lgb.Dataset(Ftr[cs].values), num_boost_round=250)
    return (rk(CoxPrior(pen, sg, m0).fit(X, t, e).predict(Xt)) + rk(WeibullPrior(pen, m0).fit(X, t, e).predict(Xt))
            + rk(gb.predict(Ft, raw_score=True)) + rk(LogRankForest(300, min_leaf=50, seed=0).fit(X, t, e).predict(Xt)))
import time, sklearn, torch
print('sklearn', sklearn.__version__, 'torch', torch.__version__, 'cpus', os.cpu_count(), flush=True)
t0 = time.time()
tab_te, = tab_risk(Ftr[cols_tab].values, t, e, [Fte.reindex(columns=cols_tab).values], WD); print('tabpfn columns', len(cols_tab))
assert np.isfinite(tab_te).all() and (len(tab_te) < 3 or np.std(tab_te) > 0)
print('tabpfn scored', len(tab_te), 'patients in', round(time.time() - t0), 's', flush=True)
tabr = TAB_W * rk(tab_te); obs = te_base['STUDYTYPE'].values == 2; assert (te_base['USUBJID'].values == Fte.index.values).all()
pred = np.where(obs, own4(cols) + tabr, own4(cols_tab) + tabr)     # coxM on observational rows, coxG on trial rows
print('observational rows', int(obs.sum()), 'columns', len(cols), '; trial rows', int((~obs).sum()), 'columns', len(cols_tab))
pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
sub = pd.DataFrame({'USUBJID': Fte.index.values, 'prediction': pred})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
