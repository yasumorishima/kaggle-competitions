"""(01-01) Component HD: learn on the training patients plus a copy of them in which each column is blanked as much MORE often
as it is blank in the rows to be ranked (p_c = clip((z_c - a_c)/(1 - a_c), 0, 0.6), z = blank share in the ranked rows,
a = in training; unsupervised use of the ranked rows' features, allowed in the notebook by the host, t771221 / #771221).
There are no trial rows in training, so the check is simulated: each validation fold is blanked with a fixed random pattern
(a share of the columns at a high rate), the rates are estimated from that fold as the kernel would, and coxKR's members
(own 4 + Kumo Tabular medium regressor at weight 2) are trained with and without the copy. Both are scored on the same
blanked fold (obs and w_equal_thirds) and on the clean fold (p = 0 there, so HD must equal the base).
usage: cv_hide.py <kumo_dir> <out.tsv> <seed> [share_cols=0.3] [rate=0.5]"""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
KD = sys.argv[1]; sys.path.insert(0, os.path.join(KD, 'lib')); sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src')
import numpy as np, pandas as pd, torch, lightgbm as lgb
import sdm, sdm.models.kumo.tabular.model as km
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from nvlib_n import *
from tabmember import pseudo_rmst
km.download_checkpoint = lambda **k: os.path.join(KD, 'w', k['filename']); torch.set_grad_enabled(False)
OUT, SEED = sys.argv[2], int(sys.argv[3]); SH = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3; RATE = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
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
def kumo(Ft, tt, et, Fv):
    y = pseudo_rmst(tt, et, float(np.quantile(tt[et == 1], 0.7)))
    d = pd.DataFrame(np.vstack([Ft.values, Fv.values]), columns=[f'c{j}' for j in range(Ft.shape[1])]); d['target'] = np.r_[y, np.zeros(len(Fv))]
    tab = sdm.TableTensor.from_pandas(df=d, stypes={c: 'numerical' for c in d}, device='cpu'); nc = len(Ft); torch.manual_seed(0)
    return -M(x_context=tab[:nc].drop_columns('target'), y_context=tab[:nc, 'target'], x_query=tab[nc:].drop_columns('target'), num_estimators=8).to_pandas().values.astype(float).mean(1)
def members(Ft, tt, et, Fvs):
    p = Prep().fit(Ft); pen, sg = prior_penalty(p.names(), 0.5, 3.0); m0 = 0.5 * pub_prior_mean(p.names(), p.sd); Xt = p.transform(Ft)
    cox = CoxPrior(pen, sg, m0).fit(Xt, tt, et); wb = WeibullPrior(pen, m0).fit(Xt, tt, et); rsf = LogRankForest(300, min_leaf=50, seed=0).fit(Xt, tt, et)
    gb = lgb.train(dict(objective=lgb_cox_obj(tt, et), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=4), lgb.Dataset(Ft.values), num_boost_round=250)
    out = []
    for Fv in Fvs:
        Xv = p.transform(Fv); out.append(rk(cox.predict(Xv)) + rk(wb.predict(Xv)) + rk(gb.predict(Fv.values, raw_score=True)) + rk(rsf.predict(Xv)) + 2 * rk(kumo(Ft, tt, et, Fv)))
    return out
def hide(Ft, p, seed):
    r = np.random.default_rng(seed); H = Ft.copy()
    for c, q in p.items():
        if q > 0: H.loc[r.random(len(H)) < q, c] = np.nan
    return H
pre = (b.MENOSTAT == 1).values; fulv = (~pre) & (b.THERAPY1 == 1).values; weq = np.zeros(n)
for m in (pre, fulv, ~(pre | fulv)): weq[m] = 1 / m.sum()
rng = np.random.default_rng(SEED + 77); blank_cols = [c for c in cols if rng.random() < SH]
print('seed', SEED, 'blanked columns', len(blank_cols), 'of', len(cols), 'rate', RATE, flush=True)
res = {k: np.zeros(n) for k in ('base_clean', 'base_blank', 'hd_blank', 'hd_clean')}
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(n), e)):
    t0 = time.time(); Ft, Fv = F.iloc[tr], F.iloc[va]; Fb = Fv.copy(); r2 = np.random.default_rng(SEED * 10 + k)
    for c in blank_cols: Fb.loc[r2.random(len(Fb)) < RATE, c] = np.nan
    a, z = Ft.isna().mean(), Fb.isna().mean(); p = {c: float(np.clip((z[c] - a[c]) / max(1 - a[c], 1e-9), 0, 0.6)) for c in cols}
    res['base_clean'][va], res['base_blank'][va] = members(Ft, t[tr], e[tr], [Fv, Fb])
    Fa = pd.concat([Ft, hide(Ft, p, SEED + k)]); ta = np.r_[t[tr], t[tr]]; ea = np.r_[e[tr], e[tr]]
    res['hd_blank'][va], = members(Fa, ta, ea, [Fb])
    res['hd_clean'][va] = res['base_clean'][va]       # p = 0 on a clean fold: the kernel would not add a copy
    print(SEED, 'fold', k, 'mean p over blanked cols', round(np.mean([p[c] for c in blank_cols]), 3), 's', round(time.time() - t0), flush=True)
rows = []
for nm, w in (('obs', np.ones(n)), ('weq', weq)):
    for key, v in res.items(): rows.append(dict(seed=SEED, design=nm, ver=key, C=round(cindex(t, e, v) if nm == 'obs' else 0, 4)))
def cw(r, w):
    ev = np.where(e == 1)[0]; num = den = 0.0
    for i in ev:
        j = np.where(t > t[i])[0]
        if len(j) == 0: continue
        ww = w[i] * w[j]; d = r[i] - r[j]; num += np.sum(ww * ((d > 0) + 0.5 * (d == 0))); den += np.sum(ww)
    return num / den
for row in rows:
    if row['design'] == 'weq': row['C'] = round(cw(res[row['ver']], weq), 4)
T = pd.DataFrame(rows); print(T.pivot_table(index='ver', columns='design', values='C').to_string()); T.to_csv(OUT, sep='\t', index=False)
np.savez(OUT.replace('.tsv', '.npz'), **res)
