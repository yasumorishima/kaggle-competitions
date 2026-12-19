"""Component F paired CV vs coxDE (same 5x5 folds as cv_pair.py).

Question measured (written before the run): does fitting toward what the score counts raise the within-stratum
Harrell C? (F1) event weights = risk-set size (Harrell/Gehan weighting) on the partial-likelihood members;
(F3) importance weights toward the unlabelled target patients (simulated here with the validation fold's
trial-like proxy patients as the target; only the proxy C is meaningful for F3, the observational stratum keeps coxDE).
usage: NV_KINDS=... NV_SEED0=100 python3 -I cv_f.py <data_root> [reps]
"""
import sys, os, warnings, time
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata, spearmanr
import lightgbm as lgb
from nvlib import load_split, build_features, partB_features, Prep, cindex, prior_penalty, B_VALUE, B_LEVEL, LONG_PREF, \
    CoxPrior, WeibullPrior, pub_prior_mean, LogRankForest, lgb_cox_obj, CoxW, WeibullW, lgb_wcox_obj, gehan_weights, \
    domain_weights, within_pct, RECORDING_COUNTS

root = sys.argv[1]; REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
KINDS = os.environ.get('NV_KINDS', 'DE,F1,F3').split(',')
base, tabs = load_split(root, 'train')
F = build_features(base, tabs); F = F.join(partB_features(base, tabs, F.index))
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int)
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
CORE = [c for c in F.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
COLS = [c for c in CORE if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
COLS = [c for c in COLS if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
PX = ((F['ecog_ECOG_first'] <= 1) & (F['THERAPY4'] == 0) & F['ecog_n'].notna() & F['qs_n'].notna() & F['vs_n'].notna()).values
print(f'proxy n={PX.sum()} kinds={KINDS}', flush=True)
rk = lambda v: rankdata(v) / len(v)
GB = dict(learning_rate=0.02, num_leaves=5, min_data_in_leaf=40, feature_fraction=0.5, bagging_fraction=0.8,
          bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=4)


def de_members(Ftr, ttr, etr, Fva, cols, flags=True):
    p = Prep(flags).fit(Ftr[cols]); pen, sg = prior_penalty(p.names(), 0.5, 3.0)
    Xtr, Xva = p.transform(Ftr[cols]), p.transform(Fva[cols]); m0 = 0.5 * pub_prior_mean(p.names(), p.sd)
    r = rk(CoxPrior(pen, sg, m0).fit(Xtr, ttr, etr).predict(Xva)) + rk(WeibullPrior(pen, m0).fit(Xtr, ttr, etr).predict(Xva))
    r = r + rk(lgb.train(dict(GB, objective=lgb_cox_obj(ttr, etr)), lgb.Dataset(Ftr[cols].values), 250).predict(Fva[cols].values, raw_score=True))
    return r + rk(LogRankForest(300, min_leaf=50, seed=0).fit(Xtr, ttr, etr).predict(Xva))


def fold_preds(Ftr, ttr, etr, Fva, pxva):
    p = Prep().fit(Ftr[COLS]); pen, sg = prior_penalty(p.names(), 0.5, 3.0)
    Xtr, Xva = p.transform(Ftr[COLS]), p.transform(Fva[COLS])
    m0 = 0.5 * pub_prior_mean(p.names(), p.sd)
    M = {}
    if any(k in ('Fnf', 'Fpct', 'Fboth') for k in KINDS):
        # percentiles inside each study: train fold and validation fold ranked separately (as train vs a test stratum)
        Ptr = within_pct(Ftr, RECORDING_COUNTS, np.zeros(len(Ftr))); Pva = within_pct(Fva, RECORDING_COUNTS, np.zeros(len(Fva)))
        Ftr2, Fva2 = Ftr.join(Ptr), Fva.join(Pva); C2 = COLS + list(Ptr.columns)
        if 'Fnf' in KINDS: M['Fnf'] = de_members(Ftr, ttr, etr, Fva, COLS, flags=False)
        if 'Fpct' in KINDS: M['Fpct'] = de_members(Ftr2, ttr, etr, Fva2, C2)
        if 'Fboth' in KINDS: M['Fboth'] = de_members(Ftr2, ttr, etr, Fva2, C2, flags=False)
    M['cox'] = CoxPrior(pen, sg, m0).fit(Xtr, ttr, etr).predict(Xva)
    wb = WeibullPrior(pen, m0).fit(Xtr, ttr, etr); M['weib'] = wb.predict(Xva)
    M['gbdt'] = lgb.train(dict(GB, objective=lgb_cox_obj(ttr, etr)), lgb.Dataset(Ftr[COLS].values), 250).predict(Fva[COLS].values, raw_score=True)
    M['rsf'] = LogRankForest(300, min_leaf=50, seed=0).fit(Xtr, ttr, etr).predict(Xva)
    if any(k.startswith('F1') for k in KINDS):
        for pw in (1.0, 0.5):
            v = gehan_weights(ttr, etr, pw)
            M[f'coxG{pw:g}'] = CoxW(pen, sg, m0, v=v).fit(Xtr, ttr, etr).predict(Xva)
            M[f'gbdtG{pw:g}'] = lgb.train(dict(GB, objective=lgb_wcox_obj(ttr, etr, v=v)), lgb.Dataset(Ftr[COLS].values), 250).predict(Fva[COLS].values, raw_score=True)
    if any(k.startswith('F3') for k in KINDS):
        w, ess = domain_weights(Xtr, Xva[pxva]); M['ess'] = ess
        M['coxW'] = CoxW(pen, sg, m0, w=w).fit(Xtr, ttr, etr).predict(Xva)
        M['weibW'] = WeibullW(pen, -m0 * wb.sigma, w=w).fit(Xtr, ttr, etr).predict(Xva)
        M['gbdtW'] = lgb.train(dict(GB, objective=lgb_wcox_obj(ttr, etr, w=w)), lgb.Dataset(Ftr[COLS].values), 250).predict(Fva[COLS].values, raw_score=True)
    return M


def combine(kind, M):
    if kind in ('Fnf', 'Fpct', 'Fboth'):
        return M[kind]
    if kind == 'DE':
        return rk(M['cox']) + rk(M['weib']) + rk(M['gbdt']) + rk(M['rsf'])
    if kind == 'F1':      # Harrell/Gehan event weights (power 1) on the two partial-likelihood members
        return rk(M['coxG1']) + rk(M['weib']) + rk(M['gbdtG1']) + rk(M['rsf'])
    if kind == 'F1h':     # power 0.5
        return rk(M['coxG0.5']) + rk(M['weib']) + rk(M['gbdtG0.5']) + rk(M['rsf'])
    if kind == 'F1cox':   # Gehan on the Cox member only
        return rk(M['coxG1']) + rk(M['weib']) + rk(M['gbdt']) + rk(M['rsf'])
    if kind == 'F3':      # importance weights toward the (unlabelled) target on Cox, Weibull, GBDT
        return rk(M['coxW']) + rk(M['weibW']) + rk(M['gbdtW']) + rk(M['rsf'])
    raise ValueError(kind)


res = {k: {'obs': [], 'px': []} for k in KINDS}; ess = []
t0 = time.time()
for rep in range(REPS):
    oof = {k: np.zeros(len(t)) for k in KINDS}; oofpx = {k: np.zeros(len(t)) for k in KINDS}
    for tri, vai in StratifiedKFold(5, shuffle=True, random_state=int(os.environ.get('NV_SEED0', 100)) + rep).split(F, e):
        M = fold_preds(F.iloc[tri], t[tri], e[tri], F.iloc[vai], PX[vai])
        if 'ess' in M: ess.append(M['ess'])
        px = PX[vai]
        for k in KINDS:
            oof[k][vai] = combine(k, M)
            # proxy-only ranks: re-rank inside the fold's proxy patients (scoring is within a stratum)
            oofpx[k][vai[px]] = rk(oof[k][vai][px])
    for k in KINDS:
        res[k]['obs'].append(cindex(t, e, oof[k]))
        res[k]['px'].append(cindex(t[PX], e[PX], oof[k][PX]))
    print(f'rep {rep} done {time.time()-t0:.0f}s', flush=True)

print(f'reps={REPS} seed0={os.environ.get("NV_SEED0", 100)} (paired diffs vs DE, t 95% CI over reps)')
ci = lambda d: 2.776 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
for k in KINDS:
    o = np.array(res[k]['obs']); x = np.array(res[k]['px'])
    do = o - np.array(res['DE']['obs']); dx = x - np.array(res['DE']['px'])
    print(f'{k:6s} obs={o.mean():.4f} proxy={x.mean():.4f} d_obs={do.mean():+.4f} [{do.mean()-ci(do):+.4f},{do.mean()+ci(do):+.4f}] '
          f'd_px={dx.mean():+.4f} [{dx.mean()-ci(dx):+.4f},{dx.mean()+ci(dx):+.4f}]  min/max d_obs {do.min():+.4f}/{do.max():+.4f}', flush=True)
for k in KINDS:
    print(k, 'spearman vs DE (last rep oof): all', round(spearmanr(oof[k], oof['DE'])[0], 4),
          'proxy', round(spearmanr(oof[k][PX], oof['DE'][PX])[0], 4))
if ess: print('F3 ESS share mean', round(float(np.mean(ess)), 3), 'min', round(float(np.min(ess)), 3))
