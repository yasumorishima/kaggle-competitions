# ---------------------------------------------------------------- coxPL: coxN2's columns; own block = linear smoothed-concordance
# member (pairlin.PairLinear, own code) instead of the four own members (Cox, Weibull, GBDT, forest); TabPFN member as coxN2.
# Measured 12-25 (5-fold x seeds 100-102, paired vs coxN2): PL alone C 0.6387 vs own linear Cox 0.6353 (+0.0035, every
# seed positive); added to coxN2 as a 7th member +0.0001 obs; own block = 4 x rank(PL) + 2 x TabPFN: obs -0.0010
# [-0.0057, +0.0034], P12 +0.0003 [-0.0045, +0.0053], Spearman 0.975 with coxN2. Question this version asks on the LB:
# does the simpler, metric-aligned own block (one linear score fitted to Harrell's pairs) move to the test at least as
# well as the 4-member stack whose CV-adopted additions have not moved (12-25 rank check).
# ---------------------------------------------------------------- coxN2: coxN + component R in the four own members
# coxN unchanged (nvlib_n.py: published priors only on columns whose meaning the data description states; masked columns
# are plain numbered inputs, no prior). Added: component R (nvlib_n2.partR_features, own code), prior-treatment timing
# from dates and the stated settings only (curative-setting therapy duration / gap / relapse within 12 months, last
# regimen duration / stop for progression / best response, any other-setting regimen, recent palliative radiotherapy,
# surgery history). It joins the four own members only; the TabPFN member keeps coxN's columns.
# Paired 5-fold x 3 seeds vs coxN's own 4 members: seeds 100-102 obs +0.0025 [-0.0010, +0.0063], P12 +0.0029
# [-0.0027, +0.0080] (every seed positive); seeds 500-502 obs +0.0031, P12 +0.0036 (every seed positive);
# shuffled-rows control obs -0.0022 / -0.0023. One of 5 versions tried (R, E, V, T, R+E); intervals cross 0.
# Component G = TabPFN v2 (pretrained weights used as a component; "Built with PriorLabs-TabPFN", Prior Labs License 1.1)
# regressing our own jackknife pseudo-values of the restricted mean PFS (tabmember.py). It joins the rank average with
# weight TAB_W. If it fails or returns a non-finite value the kernel stops: a silent fall-back would resubmit coxDE.
TAB_W = 2.0
OWN_W = 4.0          # own block weight kept at coxN2's 4 (four members x 1)
import glob, os, subprocess, sys
_w = sorted(glob.glob('/kaggle/input/**/tabpfn-2.2.1-*.whl', recursive=True))
if _w:
    WD = os.path.dirname(_w[0])
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps'] + glob.glob(WD + '/*.whl'), check=True)
else:
    WD = os.environ['NV_TABPFN']
KAPPA = 0.5
import glob, os, warnings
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
pl = PairLinear(pen, sg, m0, cox_cls=CoxPrior, mult=None, seed=0).fit(Xtr, t, e)
print('PL penalty multiplier', pl.mult_, 'inner C', pl.inner, flush=True)
rk = lambda v: rankdata(v) / len(v)
import time, sklearn, torch
print('sklearn', sklearn.__version__, 'torch', torch.__version__, 'cpus', os.cpu_count(), flush=True)
t0 = time.time()
tab_te, = tab_risk(Ftr[tab_cols].values, t, e, [Fte.reindex(columns=tab_cols).values], WD)
assert np.isfinite(tab_te).all() and (len(tab_te) < 3 or np.std(tab_te) > 0)
print('tabpfn scored', len(tab_te), 'patients in', round(time.time() - t0), 's', flush=True)
def blend(X, Fr):
    return OWN_W * rk(pl.predict(X))
print('n cols', len(cols), 'train C (in-sample)', round(cindex(t, e, blend(Xtr, Ftr[cols])), 4))
# rank within each STUDYTYPE is all that is scored; ranks over the whole test set keep the within-stratum order
pred = blend(Xte, Fte.reindex(columns=cols)) + TAB_W * rk(tab_te)
pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
sub = pd.DataFrame({'USUBJID': Fte.index.values, 'prediction': pred})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
