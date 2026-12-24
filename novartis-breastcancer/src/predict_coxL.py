# ---------------------------------------------------------------- coxL: coxG + component L (published liver-metastasis prior)
# Component L. The metastatic sites are masked (METALOC1-6). Which column is the liver is decided on the TRAINING rows only:
#   bone = the most common site (no outcome used; 65% of patients); liver = among the other sites with prevalence > 5%, the
#   one with the largest log-hazard in a joint Cox fit of the six site indicators (tiny L2). Inside every CV training fold
#   (5 folds x seeds 100-102) this rule picked METALOC4, 15 of 15 times; it is re-run here on the full training set.
# The chosen column joins components A and D like the other columns with a published effect: sign +1 (coefficient >= 0,
#   ordinary L2 instead of 3x) and a prior mean logHR +0.45 per unit (scaled by KAPPA = 0.5 as for all priors, so the centre
#   is about HR 1.25). It changes the Cox and Weibull members only; GBDT, forest and TabPFN are as in coxG.
# The +0.45 was fixed from general clinical knowledge before any lookup; published multivariable PFS hazard ratios for liver
#   metastases in HR+/HER2- advanced breast cancer on CDK4/6 inhibitor + endocrine therapy:
#   - real-world palbociclib cohort, n = 397: HR 2.22 (1.41-3.48) (PMC10487219, Table 4)
#   - CDK4/6i + ET vs ET cohort, n = 145: HR 1.26 (0.74-2.22) (Cancer Management and Research, vol. 18, Dove Press)
#   - Largillier et al., Ann Oncol 2008 (liver among the adverse sites in 1,038 metastatic patients; already a source in nvlib)
#   The centre used (HR ~1.25) sits at the low end of these, i.e. a conservative prior.
# Paired 5-fold x 3 seeds (100-102) vs coxG: obs +0.0015 [-0.0002, +0.0033], P1 +0.0023 [+0.0002, +0.0047],
#   P12 +0.0022 [+0.0003, +0.0044] (patient bootstrap, uncorrected; one of 13 versions tried, so not significant after
#   correction). Without TabPFN the same prior gives obs +0.0037 [+0.0013, +0.0065].
LIVER_PRIOR = 0.45


def liver_site(F, t, e):
    L = [f'METALOC{i}' for i in range(1, 7)]
    X = F[L].fillna(0).values.astype(float); prev = X.mean(0); bone = int(np.argmax(prev))
    b = CoxL2(1e-4).fit(X - X.mean(0), np.asarray(t, float), np.asarray(e, int)).beta
    cand = [i for i in range(6) if i != bone and prev[i] > 0.05]
    return L[max(cand, key=lambda i: b[i])]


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
LIVER = liver_site(Ftr, t, e)
PUB_LOGHR[LIVER] = LIVER_PRIOR; SIGN_PRIOR[LIVER] = +1
print('liver site (training rows only):', LIVER, flush=True)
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
def blend(X, Fr):
    return rk(cox.predict(X)) + rk(wb.predict(X)) + rk(gb.predict(Fr.values, raw_score=True)) + rk(rsf.predict(X))
print('n cols', len(cols), 'train C (in-sample)', round(cindex(t, e, blend(Xtr, Ftr[cols])), 4))
# rank within each STUDYTYPE is all that is scored; ranks over the whole test set keep the within-stratum order
pred = blend(Xte, Fte.reindex(columns=cols)) + TAB_W * rk(tab_te)
pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
sub = pd.DataFrame({'USUBJID': Fte.index.values, 'prediction': pred})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
