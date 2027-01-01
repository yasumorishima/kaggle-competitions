# ---------------------------------------------------------------- coxKT / coxKR: coxN with component KT (Kumo Tabular)
# KT_MODE 'add': coxN + KT at rank weight 1; 'replace': KT at weight 2 in place of the TabPFN member. Both forms and weights
# were fixed before the LB (01-01 registry CV, seeds 100-102, src/search1226/cv_kumo.py). Everything else is coxN.
# 'replace+cls' (coxKRC): coxKR + component KC (Kumo Tabular classifier on progressed by day 365/730/1095) at weight 1
# (01-01, src/search1226/cv_kumo_cls.py + eval_kr.py; private dataset yasunorim/nv-kumo-cls).
# 'replace+limix' (coxKRL): coxKR + component LX (LimiX-16M regressor, Built with StableAI LimiX) at weight 1
# (01-01, src/search1226/cv_limix.py + eval_kr.py; private dataset yasunorim/nv-limix).
# 'replace+limix+ps' (coxKRLS): coxKRL + component PS = Kumo Tabular and LimiX each regressing the jackknife KM survival at day 730,
# weight 1 each (01-01, src/search1226/cv_psurv.py + eval_kr.py).
# 'replace+limix+ps+l1095' (coxKRLS3): coxKRLS + LimiX on the KM survival at day 1095, weight 1 (01-01, eval_krls.py).
KT_MODE = '@KT_MODE@'
import glob as _g, os as _o
_kd = sorted(_g.glob('/kaggle/input/**/medium_regressor.pt', recursive=True))
KT_DIR = _o.path.dirname(_kd[0]) if _kd else _o.environ['NV_KUMO']
KT_MODEL = kt_setup(KT_DIR, 'medium')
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
kc_te = None
if KT_MODE == 'replace+cls':
    t0 = time.time(); KC_MODEL = kt_setup(KT_DIR, 'medium', 'classification')
    kc_te, = kc_risk(KC_MODEL, Ftr[cols].values, t, e, [Fte.reindex(columns=cols).values])
    assert np.isfinite(kc_te).all() and (len(kc_te) < 3 or np.std(kc_te) > 0)
    print('Kumo classifier scored', len(kc_te), 'patients in', round(time.time() - t0), 's', flush=True)
lx_te = None
ps_te = None
if KT_MODE in ('replace+limix', 'replace+limix+ps', 'replace+limix+ps+l1095'):
    t0 = time.time(); LXM = lx_setup(); lx_te = lx_risk(LXM, Ftr[cols].values, t, e, Fte.reindex(columns=cols).values)
    assert np.isfinite(lx_te).all() and (len(lx_te) < 3 or np.std(lx_te) > 0)
    print('LimiX scored', len(lx_te), 'patients in', round(time.time() - t0), 's', flush=True)
    if KT_MODE in ('replace+limix+ps', 'replace+limix+ps+l1095'):
        t0 = time.time(); yps = pseudo_surv(t, e, 730.0); Xa, Xb = Ftr[cols].values, Fte.reindex(columns=cols).values
        ps_te = rk(kt_risk_y(KT_MODEL, Xa, yps, Xb)) + rk(lx_risk_y(LXM, Xa, yps, Xb))
        assert np.isfinite(ps_te).all()
        print('PS members scored in', round(time.time() - t0), 's', flush=True)
    if KT_MODE == 'replace+limix+ps+l1095':
        t0 = time.time(); ps_te = ps_te + rk(lx_risk_y(LXM, Xa, pseudo_surv(t, e, 1095.0), Xb))
        assert np.isfinite(ps_te).all(); print('LimiX 1095 scored in', round(time.time() - t0), 's', flush=True)
if KT_MODE == 'add':
    tab_te, = tab_risk(Ftr[cols].values, t, e, [Fte.reindex(columns=cols).values], WD)
    assert np.isfinite(tab_te).all() and (len(tab_te) < 3 or np.std(tab_te) > 0)
    print('tabpfn scored', len(tab_te), 'patients in', round(time.time() - t0), 's', flush=True)
t0 = time.time()
kt_te, = kt_risk(KT_MODEL, Ftr[cols].values, t, e, [Fte.reindex(columns=cols).values])
assert np.isfinite(kt_te).all() and (len(kt_te) < 3 or np.std(kt_te) > 0)
print('Kumo Tabular scored', len(kt_te), 'patients in', round(time.time() - t0), 's', flush=True)
def blend(X, Fr):
    return rk(cox.predict(X)) + rk(wb.predict(X)) + rk(gb.predict(Fr.values, raw_score=True)) + rk(rsf.predict(X))
print('n cols', len(cols), 'train C (in-sample)', round(cindex(t, e, blend(Xtr, Ftr[cols])), 4))
# rank within each STUDYTYPE is all that is scored; ranks over the whole test set keep the within-stratum order
pred = blend(Xte, Fte.reindex(columns=cols)) + (TAB_W * rk(tab_te) + 1.0 * rk(kt_te) if KT_MODE == 'add' else 2.0 * rk(kt_te) + (1.0 * rk(kc_te) if kc_te is not None else 0.0) + (1.0 * rk(lx_te) if lx_te is not None else 0.0) + (ps_te if ps_te is not None else 0.0))
pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
sub = pd.DataFrame({'USUBJID': Fte.index.values, 'prediction': pred})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
