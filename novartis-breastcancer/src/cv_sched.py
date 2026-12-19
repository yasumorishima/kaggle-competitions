"""Component F: schedule-invariant on-treatment windows, paired CV vs coxDE, on the real record days and on a
simulated trial visit schedule.

Question (written before the run): the trial stratum (half the score, no labels) follows a protocol schedule. In the
MONALEESA-type protocols the questionnaires (QLQ-C30-type QS1/QS2) are filled every 8 weeks, i.e. around day 56
(visit window about +-7 days), while in the registry they fall at day 85-99. coxB-coxDE take the 'late' value as the
mean over [57, 99], so for trial patients the on-treatment questionnaire is lost about half the time (imputed + flag).
F takes the latest assessment in [29, 99] instead. Measured: (a) obs CV and proxy on the real days (F must not lose),
(b) the same validation patients with their questionnaire records in [57, 99] moved to day 56 + U{-7..7}
(trained on real days, as in the test), paired vs coxDE under the same shift.
usage: NV_SEED0=100 python3 -I cv_sched.py <data_root> [reps]
"""
import sys, os, warnings, time
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata, spearmanr
import lightgbm as lgb
from nvlib import load_split, build_features, partB_features, Prep, cindex, prior_penalty, B_VALUE, B_LEVEL, LONG_PREF, \
    CoxPrior, WeibullPrior, pub_prior_mean, LogRankForest, lgb_cox_obj, within_pct, RECORDING_COUNTS

root = sys.argv[1]; REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SEED0 = int(os.environ.get('NV_SEED0', 100))
base, tabs = load_split(root, 'train')
F0 = build_features(base, tabs)
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int)

# simulated trial questionnaire schedule (one jitter per patient, same for QS1 and QS2)
rng = np.random.default_rng(SEED0)
jit = dict(zip(base['USUBJID'], rng.integers(-7, 8, len(base))))
stabs = dict(tabs)
for tb in ('QS1', 'QS2'):
    d = tabs[tb].copy(); m = (d['QSDAY'] >= 57) & (d['QSDAY'] <= 99)
    d.loc[m, 'QSDAY'] = 56 + d.loc[m, 'USUBJID'].map(jit).values
    stabs[tb] = d

# version: (late window, missing-value flags, recording counts as within-study percentiles)
ALLV = {'DE': ('mean57', True, False), 'Fs': ('last29', True, False), 'Fnf': ('mean57', False, False),
        'Fpct': ('mean57', True, True), 'F': ('last29', False, True), 'Fns': ('last29', False, False)}
VERS = {k: ALLV[k] for k in os.environ.get('NV_VERS', 'DE,Fs,Fnf,Fpct,F').split(',')}
FR = {v: F0.join(partB_features(base, tabs, F0.index, late_mode=kw[0])) for v, kw in VERS.items()}
FS = {v: F0.join(partB_features(base, stabs, F0.index, late_mode=kw[0])) for v, kw in VERS.items()}
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
CORE = [c for c in FR['DE'].columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
        and c not in ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')]
COLS = [c for c in CORE if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
COLS = [c for c in COLS if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
PX = ((F0['ecog_ECOG_first'] <= 1) & (F0['THERAPY4'] == 0) & F0['ecog_n'].notna() & F0['qs_n'].notna() & F0['vs_n'].notna()).values
for v in VERS:
    print(v, 'B_ql_late missing: real', round(FR[v]['B_ql_late'].isna().mean(), 3), 'shifted', round(FS[v]['B_ql_late'].isna().mean(), 3))
rk = lambda v: rankdata(v) / len(v)
GB = dict(learning_rate=0.02, num_leaves=5, min_data_in_leaf=40, feature_fraction=0.5, bagging_fraction=0.8,
          bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=4)


def de_fit_predict(Ftr, ttr, etr, Fvas, flags=True, pct=False):
    cols = COLS
    if pct:   # percentiles inside the training fold and inside each validation set separately (= inside a test stratum)
        Ftr = Ftr.join(within_pct(Ftr, RECORDING_COUNTS, np.zeros(len(Ftr))))
        Fvas = [F.join(within_pct(F, RECORDING_COUNTS, np.zeros(len(F)))) for F in Fvas]
        cols = COLS + ['P_' + c for c in RECORDING_COUNTS]
    p = Prep(flags).fit(Ftr[cols]); pen, sg = prior_penalty(p.names(), 0.5, 3.0)
    Xtr = p.transform(Ftr[cols]); m0 = 0.5 * pub_prior_mean(p.names(), p.sd)
    cox = CoxPrior(pen, sg, m0).fit(Xtr, ttr, etr); wb = WeibullPrior(pen, m0).fit(Xtr, ttr, etr)
    gb = lgb.train(dict(GB, objective=lgb_cox_obj(ttr, etr)), lgb.Dataset(Ftr[cols].values), 250)
    rsf = LogRankForest(300, min_leaf=50, seed=0).fit(Xtr, ttr, etr)
    out = []
    for Fva in Fvas:
        X = p.transform(Fva[cols])
        out.append(rk(cox.predict(X)) + rk(wb.predict(X)) + rk(gb.predict(Fva[cols].values, raw_score=True)) + rk(rsf.predict(X)))
    return out


KEYS = [f'{v}_{s}' for v in VERS for s in ('real', 'sim')]
res = {k: {'obs': [], 'px': []} for k in KEYS}
t0 = time.time()
for rep in range(REPS):
    oof = {k: np.zeros(len(t)) for k in KEYS}
    for tri, vai in StratifiedKFold(5, shuffle=True, random_state=SEED0 + rep).split(F0, e):
        for v in VERS:
            a, b = de_fit_predict(FR[v].iloc[tri], t[tri], e[tri], [FR[v].iloc[vai], FS[v].iloc[vai]], VERS[v][1], VERS[v][2])
            oof[f'{v}_real'][vai] = a; oof[f'{v}_sim'][vai] = b
    for k in KEYS:
        res[k]['obs'].append(cindex(t, e, oof[k])); res[k]['px'].append(cindex(t[PX], e[PX], oof[k][PX]))
    print(f'rep {rep} {time.time()-t0:.0f}s', flush=True)

ci = lambda d: 2.776 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
print(f'reps={REPS} seed0={SEED0}; paired diffs (t 95% CI over reps)')
for k in KEYS:
    ref = 'DE_' + k.split('_')[1]
    o = np.array(res[k]['obs']); x = np.array(res[k]['px'])
    do = o - np.array(res[ref]['obs']); dx = x - np.array(res[ref]['px'])
    print(f'{k:8s} obs={o.mean():.4f} proxy={x.mean():.4f} vs {ref}: d_obs={do.mean():+.4f} [{do.mean()-ci(do):+.4f},{do.mean()+ci(do):+.4f}] '
          f'd_px={dx.mean():+.4f} [{dx.mean()-ci(dx):+.4f},{dx.mean()+ci(dx):+.4f}]')
for v in VERS:   # what the simulated schedule costs each version (sim minus real, same model)
    do = np.array(res[f'{v}_sim']['obs']) - np.array(res[f'{v}_real']['obs'])
    dx = np.array(res[f'{v}_sim']['px']) - np.array(res[f'{v}_real']['px'])
    print(f'{v:3s} schedule cost sim-real: obs {do.mean():+.4f} [{do.mean()-ci(do):+.4f},{do.mean()+ci(do):+.4f}] proxy {dx.mean():+.4f} [{dx.mean()-ci(dx):+.4f},{dx.mean()+ci(dx):+.4f}]')
for k in KEYS:
    print(k, 'spearman vs DE_real (last rep):', round(spearmanr(oof[k], oof['DE_real'])[0], 4),
          '| vs DE_sim:', round(spearmanr(oof[k], oof['DE_sim'])[0], 4))
