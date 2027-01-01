"""(01-01) Component PL: pseudo-labelled ranked rows in Kumo Tabular's context. LOGO check: each treatment group in turn plays
the unlabelled 'trial' stratum. Base = coxKR members trained on the other groups (own 4 + 2 x Kumo). PL = the same, but the
Kumo context also holds the top and bottom 25% of the held group by the base score, with pseudo-targets = the 20% / 80%
quantiles of the training pseudo-values (high risk -> short restricted mean). C is measured inside the held group.
Limit: training has no trial-only columns, so only the self-training part is measured here. usage: cv_pl.py <kumo_dir> <out.tsv>"""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
KD = sys.argv[1]; sys.path.insert(0, os.path.join(KD, 'lib')); sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src')
import numpy as np, pandas as pd, torch, lightgbm as lgb
import sdm, sdm.models.kumo.tabular.model as km
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from nvlib_n import *
from tabmember import pseudo_rmst
km.download_checkpoint = lambda **k: os.path.join(KD, 'w', k['filename']); torch.set_grad_enabled(False)
OUT = sys.argv[2]
R = '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'
b, tb = load_split(R, 'train'); F = build_features(b, tb); F = F.join(partB_features(b, tb, F.index))
AE = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
core = [c for c in F.columns if not c.startswith(AE) and not c.startswith('B_') and not c.endswith(('_n', 'lastday')) and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
F = F[cols].astype(float)
t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
M = sdm.models.KumoTabular(task='regression', size='medium', device='cpu')
rk = lambda v: rankdata(v) / len(v)
def kumo(Ft, tt, et, Fv, extra=None):
    y = pseudo_rmst(tt, et, float(np.quantile(tt[et == 1], 0.7)))
    if extra is not None:
        Fx, q = extra; Ft = pd.concat([Ft, Fx]); y = np.r_[y, np.where(q > 0, np.quantile(y, 0.2), np.quantile(y, 0.8))]
    d = pd.DataFrame(np.vstack([Ft.values, Fv.values]), columns=[f'c{j}' for j in range(Ft.shape[1])]); d['target'] = np.r_[y, np.zeros(len(Fv))]
    tab = sdm.TableTensor.from_pandas(df=d, stypes={c: 'numerical' for c in d}, device='cpu'); nc = len(Ft); torch.manual_seed(0)
    return -M(x_context=tab[:nc].drop_columns('target'), y_context=tab[:nc, 'target'], x_query=tab[nc:].drop_columns('target'), num_estimators=8).to_pandas().values.astype(float).mean(1)
def members(Ft, tt, et, Fvs, extra=None):
    p = Prep().fit(Ft); pen, sg = prior_penalty(p.names(), 0.5, 3.0); m0 = 0.5 * pub_prior_mean(p.names(), p.sd); Xt = p.transform(Ft)
    cox = CoxPrior(pen, sg, m0).fit(Xt, tt, et); wb = WeibullPrior(pen, m0).fit(Xt, tt, et); rsf = LogRankForest(300, min_leaf=50, seed=0).fit(Xt, tt, et)
    gb = lgb.train(dict(objective=lgb_cox_obj(tt, et), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=4), lgb.Dataset(Ft.values), num_boost_round=250)
    out = []
    for Fv in Fvs:
        Xv = p.transform(Fv); out.append(rk(cox.predict(Xv)) + rk(wb.predict(Xv)) + rk(gb.predict(Fv.values, raw_score=True)) + rk(rsf.predict(Xv)) + 2 * rk(kumo(Ft, tt, et, Fv, extra)))
    return out
pre = (b.MENOSTAT == 1).values; fulv = (~pre) & (b.THERAPY1 == 1).values
G = {'premenopausal': pre, 'fulvestrant': fulv, 'other': ~(pre | fulv)}; rows = []
for g, m in G.items():
    t0 = time.time(); tr, va = np.where(~m)[0], np.where(m)[0]
    Ft, Fv = F.iloc[tr], F.iloc[va]
    base, = members(Ft, t[tr], e[tr], [Fv])
    lo, hi = np.quantile(base, [0.25, 0.75]); sel = (base >= hi) | (base <= lo)
    pl, = members(Ft, t[tr], e[tr], [Fv], extra=(Fv[sel], np.where(base[sel] >= hi, 1, -1)))
    cb, cp = cindex(t[va], e[va], base), cindex(t[va], e[va], pl)
    rows.append(dict(group=g, n=len(va), C_base=round(cb, 4), C_pl=round(cp, 4), d=round(cp - cb, 4)))
    print(rows[-1], 's', round(time.time() - t0), flush=True)
T = pd.DataFrame(rows); print(T.to_string(index=False)); print('mean d', round(T.d.mean(), 4)); T.to_csv(OUT, sep='\t', index=False)
