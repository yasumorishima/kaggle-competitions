# ---------------------------------------------------------------- coxN3: coxN2, with the trial stratum ranked by a trial-like copy
# coxN2 unchanged for the registry rows (STUDYTYPE 2): coxN + component R in the own 4 members, TabPFN RMST member x 2.
# Component Y (own code): the rows of the trial stratum (STUDYTYPE 1) are ranked by a second copy of the own 4 members
# (same columns, priors and settings) trained only on the trial-like training patients (nvlib_n3.trial_like: first
# ECOG <= 1, no chemotherapy partner, ECOG / questionnaire / vital-sign records present; 742 of 1,146), plus coxN2's
# TabPFN member (trained on all patients) with the same weight. Only the ranks inside each STUDYTYPE are scored, so the
# two strata can come from different versions. The TabPFN member trained on the subset as well was measured clearly
# negative (seed 100: P12 -0.0094 [-0.0194, -0.0001]) and is not used.
# Question tested: does a model fitted on trial-like patients rank trial-like patients better than the model fitted on all?
# Paired 5-fold x 3 seeds (100-102) on the trial-like validation patients vs coxN2: see requests/drafts/coxN3.json and
# data/cv/coxN3/ (own 4 members only: P1 -0.0020 [-0.0065, +0.0023], P12 -0.0021 [-0.0065, +0.0031], every seed negative;
# random-subset control P12 -0.0053). Inside the noise; submitted as a risk-allowed test of the trial-stratum question.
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
Ftr = Ftr.join(partR_features(tr_base, tr_tabs, Ftr.index))
Fte = Fte.join(partR_features(te_base, te_tabs, Fte.index))
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in Ftr.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n') and not c.startswith('R_')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
tab_cols = list(cols)                                                       # TabPFN member: coxN's columns
cols = cols + [c for c in Ftr.columns if c.startswith('R_') and Ftr[c].nunique() > 1]   # own members: + component R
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
tab_te, = tab_risk(Ftr[tab_cols].values, t, e, [Fte.reindex(columns=tab_cols).values], WD)
assert np.isfinite(tab_te).all() and (len(tab_te) < 3 or np.std(tab_te) > 0)
print('tabpfn scored', len(tab_te), 'patients in', round(time.time() - t0), 's', flush=True)
def blend(X, Fr):
    return rk(cox.predict(X)) + rk(wb.predict(X)) + rk(gb.predict(Fr.values, raw_score=True)) + rk(rsf.predict(X))
print('n cols', len(cols), 'train C (in-sample)', round(cindex(t, e, blend(Xtr, Ftr[cols])), 4))
# rank within each STUDYTYPE is all that is scored; ranks over the whole test set keep the within-stratum order
pred = blend(Xte, Fte.reindex(columns=cols)) + TAB_W * rk(tab_te)
pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)

# ---------------------------------------------------------------- component Y: trial-like copy for the trial stratum
t0 = time.time()
tl = trial_like(Ftr)
print('trial-like training patients', int(tl.sum()), 'of', len(tl), flush=True)
FtrY, tY, eY = Ftr[tl], t[tl], e[tl]
pY = Prep().fit(FtrY[cols])
penY, sgY = prior_penalty(pY.names(), 0.5, 3.0)
XtrY, XteY = pY.transform(FtrY[cols]), pY.transform(Fte.reindex(columns=cols))
m0Y = KAPPA * pub_prior_mean(pY.names(), pY.sd)
coxY = CoxPrior(penY, sgY, m0Y).fit(XtrY, tY, eY)
wbY = WeibullPrior(penY, m0Y).fit(XtrY, tY, eY)
rsfY = LogRankForest(300, min_leaf=50, seed=0).fit(XtrY, tY, eY)
gbY = lgb.train(dict(params, objective=lgb_cox_obj(tY, eY)), lgb.Dataset(FtrY[cols].values), num_boost_round=250)
FteR = Fte.reindex(columns=cols)
predY = (rk(coxY.predict(XteY)) + rk(wbY.predict(XteY)) + rk(gbY.predict(FteR.values, raw_score=True)) + rk(rsfY.predict(XteY))
         + TAB_W * rk(tab_te))                                          # TabPFN member: coxN2's (all patients)
predY = np.nan_to_num(predY, nan=0.0, posinf=0.0, neginf=0.0)
trial = (pd.to_numeric(te_base.set_index('USUBJID').reindex(Fte.index)['STUDYTYPE'], errors='coerce') == 1).values
pred = np.where(trial, predY, pred)
print('component Y:', int(trial.sum()), 'trial rows re-ranked in', round(time.time() - t0), 's', flush=True)
sub = pd.DataFrame({'USUBJID': Fte.index.values, 'prediction': pred})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
