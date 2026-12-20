# ---------------------------------------------------------------- coxF: component F = protocol-invariant inputs (on top of coxDE)
# coxDE (rank average of own prior-centred Cox + own prior-centred Weibull AFT + LightGBM with own Cox gradient + own
# log-rank survival forest) with the inputs changed so that each one means the same under a trial protocol as in the
# registry it was learned from (record availability and record timing are registry habits, not patient traits):
#  (1) no missing-value indicators: registry missingness reflects follow-up intensity; protocol records are complete;
#  (2) on-treatment 'late' value = latest assessment in [29, 99] (coxDE: mean over [57, 99]); trial questionnaires are
#      8-weekly (around day 56, often before day 57), the registry ones fall at day 85-99.
# Tried and left out: recording counts as within-study percentiles (0 in CV). The no-flag idea is also discussed in a
# public notebook (malyshevdanil, 'Compact Clinical Cox, No Missing Flags'); read only, no code used. All code is own.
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
Ftr = Ftr.join(partB_features(tr_base, tr_tabs, Ftr.index, late_mode='last29'))
Fte = Fte.join(partB_features(te_base, te_tabs, Fte.index, late_mode='last29'))
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in Ftr.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
t = tr_base['PROGRESSDAY'].values.astype(float); e = tr_base['PROGRESS'].values.astype(int)
p = Prep(flags=False).fit(Ftr[cols])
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
def blend(X, Fr):
    return rk(cox.predict(X)) + rk(wb.predict(X)) + rk(gb.predict(Fr.values, raw_score=True)) + rk(rsf.predict(X))
print('n cols', len(cols), 'n inputs', Xtr.shape[1], 'train C (in-sample)', round(cindex(t, e, blend(Xtr, Ftr[cols])), 4))
# rank within each STUDYTYPE is all that is scored; ranks over the whole test set keep the within-stratum order
pred = blend(Xte, Fte.reindex(columns=cols))
pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
sub = pd.DataFrame({'USUBJID': Fte.index.values, 'prediction': pred})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
