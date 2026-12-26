# ---------------------------------------------------------------- coxDPT: coxN + component DPT (TabDPT v1.3 member)
# 12-26: TabDPT (Layer 6, Apache 2.0, arXiv 2410.18164) is pretrained on real OpenML tables, unlike TabPFN v2 / TabICL /
# SurvivalPFN (synthetic priors). It regresses the same own jackknife pseudo-values of the restricted mean PFS as the TabPFN
# member, on the same columns (dptmember.py), and joins coxN's rank average with weight DPT_W (fixed before measuring).
# The package is vendored in the private dataset yasunorim/nv-tabdpt (two patches: omegaconf -> a small dict class, faiss
# import optional; retrieval is not used). Everything else is coxN unchanged (below).
DPT_W = 1.0
import glob as _g, os as _o, shutil as _sh, sys as _s
_dw = sorted(_g.glob('/kaggle/input/**/tabdpt1_3.safetensors', recursive=True))
DPT_WEIGHTS = _dw[0] if _dw else _o.environ['NV_TABDPT']
_pk = '/tmp/dptlib/tabdpt' if _dw else _o.path.join(_o.environ.get('NV_DPTLIB', '.'), 'tabdpt')
if _dw:
    _o.makedirs(_pk, exist_ok=True)
    for _f in _g.glob(_o.path.join(_o.path.dirname(_dw[0]), 'tabdpt__*.py')):
        _sh.copy(_f, _o.path.join(_pk, _o.path.basename(_f)[len('tabdpt__'):]))
DPT_LIB = _o.path.dirname(_pk)
# ---------------------------------------------------------------- coxN: coxG with no meaning assigned to masked columns
# Same members, columns and weights as coxG. Built on nvlib_n.py: published priors only on columns whose meaning the data
# description states; masked columns (METALOC*, RECSTATUS*, PTMEDNAM classes, AE codes) are plain numbered inputs, no prior.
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
torch.set_num_threads(max(1, os.cpu_count() or 1))
dpt_te, = dpt_risk(Ftr[cols].values, t, e, [Fte.reindex(columns=cols).values], DPT_LIB, DPT_WEIGHTS)
assert np.isfinite(dpt_te).all() and (len(dpt_te) < 3 or np.std(dpt_te) > 0)
print('TabDPT scored', len(dpt_te), 'patients in', round(time.time() - t0), 's', flush=True)
def blend(X, Fr):
    return rk(cox.predict(X)) + rk(wb.predict(X)) + rk(gb.predict(Fr.values, raw_score=True)) + rk(rsf.predict(X))
print('n cols', len(cols), 'train C (in-sample)', round(cindex(t, e, blend(Xtr, Ftr[cols])), 4))
# rank within each STUDYTYPE is all that is scored; ranks over the whole test set keep the within-stratum order
pred = blend(Xte, Fte.reindex(columns=cols)) + TAB_W * rk(tab_te) + DPT_W * rk(dpt_te)
pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
sub = pd.DataFrame({'USUBJID': Fte.index.values, 'prediction': pred})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
