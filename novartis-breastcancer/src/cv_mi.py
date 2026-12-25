"""(component MI) cv_n3.py with one change: the own linear/forest members (cox, wb, rsf) get their missing values from
an iterative regression imputer (miprep.MIPrep, fitted on the training fold only) instead of the training median.
Modes: ref (= cv_n3 ref, median) | MI | MIctl (imputer fitted on column-wise permuted training rows = cross-column
information destroyed; control). GBDT keeps native NaN handling as in coxN2. Writes own_<mode>_<S0>.npz into NV_WORK.
usage: NV_WORK=<dir> NV_SEED0=100 python3 -I cv_mi.py <src_dir> <data_root> <mode> /dev/null
--- original cv_n3 docstring follows ---
(coxN3) Own-4-member OOF for component Y and for the other forms measured on 12-25, all on coxN2's own 4 members
(cox, wb, gb, rsf; kappa 0.5, nvlib_n priors, group R in). The paired comparison against the full coxN2 (own 4 + 2 x
TabPFN RMST member) is cv_n3_eval.py.
usage: NV_WORK=<dir> NV_SEED0=100 python3 -I cv_n3.py <src_dir> <data_root> <mode> /dev/null
modes: ref (coxN2 own 4) | Y (+ Yctl): train only on the trial-like patients of the training fold (control: as many
  training patients at random) | T1 (+ctl): per-study standardisation of ECOG/weight/QoL with the validation fold's
  features as the test rows | T2 (+ctl): imputer/scaler fitted on training + validation features | W: landmark own Cox
  (at risk at day 180, censored at 730). Writes own_<mode>_<seed>.npz (or mem_W_<seed>.npz) into NV_WORK.
Folds: StratifiedKFold(5, shuffle, seed) on PROGRESS, seeds S0..S0+2. Validation targets are never used for fitting.
"""
import json, os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
import nvlib_n3 as L
from miprep import MIPrep

ROOT, MODE, OUT = sys.argv[2], sys.argv[3], sys.argv[4]; PRE = "ref"; MI_MODE = MODE
S0 = int(os.environ.get('NV_SEED0', '100')); SEEDS = [S0, S0 + 1, S0 + 2]; TH = int(os.environ.get('NV_TH', '3')); HERE = os.path.dirname(os.path.abspath(__file__))
AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
COUNTS = ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')
rk = lambda v: rankdata(v) / len(v)

base, tabs = L.load_split(ROOT, 'train')
ids = base.set_index('USUBJID').index
t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int); n = len(t)
rng = np.random.default_rng(100)                       # same schedule simulation as autocv.Data (sim_seed 100)
jit = dict(zip(base['USUBJID'], rng.integers(-7, 8, len(base))))
stabs = dict(tabs)
for tb in ('QS1', 'QS2'):
    d = tabs[tb].copy(); msk = (d['QSDAY'] >= 57) & (d['QSDAY'] <= 99)
    d.loc[msk, 'QSDAY'] = 56 + d.loc[msk, 'USUBJID'].map(jit).values; stabs[tb] = d
F0 = L.build_features(base, tabs); F0s = L.build_features(base, stabs)
PX = ((F0['ecog_ECOG_first'] <= 1) & (F0['THERAPY4'] == 0) & F0['ecog_n'].notna() & F0['qs_n'].notna()
      & F0['vs_n'].notna()).values
FR = F0.join(L.partB_features(base, tabs, ids)); FS = F0s.join(L.partB_features(base, stabs, ids))
FR = FR.join(L.partR_features(base, tabs, ids)); FS = FS.join(L.partR_features(base, stabs, ids))
rcols = [c for c in FR.columns if c.startswith('R_') and FR[c].nunique() > 1]     # coxN2: group R in the own members
extra = []
KEEP = [k for k in os.environ.get('NV_KEEP', '').split(',') if k]
if PRE != 'ref':
    for p in PRE.split(','):
        FR = FR.join(L.PARTS[p](base, tabs, ids)); FS = FS.join(L.PARTS[p](base, stabs, ids))
    extra = [c for c in FR.columns if c.startswith(tuple(PRE.split(','))) and FR[c].nunique() > 1
             and (not KEEP or any(k in c for k in KEEP))]
    print('group', extra, flush=True)


def columns(F):
    core = [c for c in F.columns if not c.startswith(AE_PREF) and not c.startswith('B_') and not c.endswith(('_n', 'lastday'))
            and c not in COUNTS and not c.startswith(tuple(L.PARTS))]
    cols = [c for c in core if not c.startswith(L.LONG_PREF)] + L.B_VALUE + L.B_LEVEL
    cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
    return [c for c in cols if c in F.columns] + rcols + extra


def fit_predict(Ftr, ttr, etr, Fvas):
    cols = columns(Ftr)
    p = L.Prep().fit(Ftr[cols]); names = p.names()
    pen, sg = L.prior_penalty(names, 0.5, 3.0)
    Xtr = p.transform(Ftr[cols]); m0 = 0.5 * L.pub_prior_mean(names, p.sd)
    mem = {'cox': L.CoxPrior(pen, sg, m0).fit(Xtr, ttr, etr), 'wb': L.WeibullPrior(pen, m0).fit(Xtr, ttr, etr),
           'rsf': L.LogRankForest(300, min_leaf=50, seed=0).fit(Xtr, ttr, etr)}
    prm = dict(objective=L.lgb_cox_obj(ttr, etr), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
               feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=1)
    mem['gb'] = lgb.train(prm, lgb.Dataset(Ftr[cols].values), 250)
    out = []
    for Fva in Fvas:
        X = p.transform(Fva.reindex(columns=cols)); s = np.zeros(len(Fva))
        for k, m in mem.items():
            s = s + rk(m.predict(Fva.reindex(columns=cols).values, raw_score=True) if k == 'gb' else m.predict(X))
        out.append(s)
    return out




def _models(Ftr, ttr, etr, cols, Fctx):
    """own 4 members; the imputer/scaler (Prep) is fitted on Fctx (train rows, plus context rows for T2)."""
    p = (MIPrep(seed=0, decorrelate=(MI_MODE == 'MIctl')) if MI_MODE.startswith('MI') else L.Prep()).fit(Fctx[cols]); names = p.names()
    pen, sg = L.prior_penalty(names, 0.5, 3.0)
    Xtr = p.transform(Ftr[cols]); m0 = 0.5 * L.pub_prior_mean(names, p.sd)
    mem = {'cox': L.CoxPrior(pen, sg, m0).fit(Xtr, ttr, etr), 'wb': L.WeibullPrior(pen, m0).fit(Xtr, ttr, etr),
           'rsf': L.LogRankForest(300, min_leaf=50, seed=0).fit(Xtr, ttr, etr)}
    prm = dict(objective=L.lgb_cox_obj(ttr, etr), learning_rate=0.02, num_leaves=5, min_data_in_leaf=40,
               feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=1)
    mem['gb'] = lgb.train(prm, lgb.Dataset(Ftr[cols].values), 250)
    return p, mem


def _score(p, mem, Fva, cols):
    X = p.transform(Fva.reindex(columns=cols)); s = np.zeros(len(Fva))
    for k, m in mem.items():
        s = s + rk(m.predict(Fva.reindex(columns=cols).values, raw_score=True) if k == 'gb' else m.predict(X))
    return s


def _restudy(F, Fstudy, Fref, cols):
    """T1: express F's columns on the reference scale through its own study's mean/sd: mu_ref + sd_ref (x - mu_s) / sd_s."""
    F = F.copy()
    for c in cols:
        mu_s, sd_s = Fstudy[c].mean(), Fstudy[c].std(); mu_r, sd_r = Fref[c].mean(), Fref[c].std()
        if np.isfinite(sd_s) and sd_s > 0 and np.isfinite(sd_r) and sd_r > 0:
            F[c] = mu_r + sd_r * (F[c] - mu_s) / sd_s
    return F


def fit_predict_ctx(Ftr, ttr, etr, Fre, Fsi, mode, Fdecoy):
    """Fre = validation rows as recorded (same study as training), Fsi = validation rows on the simulated trial schedule
    (their own study). Fdecoy = as many training rows (recorded) as validation rows: the 'wrong context' control."""
    cols = columns(Ftr)
    if mode in ('T1', 'T1ctl'):
        sc = [c for c in cols if c in TCOLS]
        obs = pd.concat([Ftr, Fre])                                         # the registry study: training + its test rows
        Ftr2 = _restudy(Ftr, obs, Ftr, sc); Fre2 = _restudy(Fre, obs, Ftr, sc)
        Fsi2 = _restudy(Fsi, Fdecoy if mode == 'T1ctl' else Fsi, Ftr, sc)   # the other study: its own rows
        p, mem = _models(Ftr2, ttr, etr, cols, Ftr2)
        return _score(p, mem, Fre2, cols), _score(p, mem, Fsi2, cols)
    if mode in ('T2', 'T2ctl'):
        ctx_re = Fdecoy if mode == 'T2ctl' else Fre; ctx_si = Fdecoy if mode == 'T2ctl' else Fsi
        p, mem = _models(Ftr, ttr, etr, cols, pd.concat([Ftr, ctx_re]))
        a = _score(p, mem, Fre, cols)
        p, mem = _models(Ftr, ttr, etr, cols, pd.concat([Ftr, ctx_si]))
        return a, _score(p, mem, Fsi, cols)
    if mode == 'W':                 # component W: landmark own Cox, at risk at day 180, censored at day 730
        lm = ttr > LM0
        Fl, tl = Ftr[lm], np.minimum(ttr[lm], LM1); el = ((etr[lm] == 1) & (ttr[lm] <= LM1)).astype(int)
        p = L.Prep().fit(Fl[cols]); names = p.names(); pen, sg = L.prior_penalty(names, 0.5, 3.0)
        cox = L.CoxPrior(pen, sg, 0.5 * L.pub_prior_mean(names, p.sd)).fit(p.transform(Fl[cols]), tl, el)
        return [cox.predict(p.transform(F.reindex(columns=cols))) for F in (Fre, Fsi)]
    p, mem = _models(Ftr, ttr, etr, cols, Ftr)
    return _score(p, mem, Fre, cols), _score(p, mem, Fsi, cols)


LM0, LM1 = 180.0, 730.0


# T1 standardises the ECOG / weight / QoL value columns (component B levels and changes) within each study
TCOLS = set(c for c in L.B_VALUE + L.B_LEVEL if c.startswith(('B_ecog_', 'B_wt_', 'B_ql_', 'B_fn_', 'B_sy_', 'B_bsy_', 'B_bfn_')))
FRAMES = {}


def one(job):
    tag, s, tr, va = job
    R, S = FRAMES[tag]
    if tag == 'Y':                  # component Y: train only on the trial-like patients of the training fold
        tr = tr[PX[tr]]
    elif tag == 'Yctl':             # control: as many training patients drawn at random, trial-likeness ignored
        tr = np.sort(np.random.default_rng(20_000 + s).choice(tr, int(PX[tr].sum()), replace=False))
    dec = np.random.default_rng(10_000 + s * 10 + len(va) % 7).choice(tr, len(va), replace=False)
    a, b = fit_predict_ctx(R.iloc[tr], t[tr], e[tr], R.iloc[va], S.iloc[va], tag, R.iloc[dec])
    return tag, s, va, a, b


def run(tags):
    jobs = [(tg, s, tr, va) for tg in tags for s in SEEDS
            for tr, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)]
    oof = {(tg, s): [np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)] for tg in tags for s in SEEDS}
    with mp.get_context('fork').Pool(TH) as pool:
        for tg, s, va, a, b in pool.imap_unordered(one, jobs):
            o = oof[(tg, s)]; o[0][va] = a; o[1][va] = b; o[2][va] += 1
    for k, o in oof.items():
        assert (o[2] == 1).all() and np.isfinite(o[0]).all() and np.isfinite(o[1]).all(), k
    return {k: (o[0], o[1]) for k, o in oof.items()}



t0 = time.time()
TAGS = [MODE]
for tg in TAGS:
    FRAMES[tg] = (FR, FS)
o = run(TAGS)
for tg in TAGS:
    if tg == 'W':                   # raw member risk, same layout as the TabPFN member files (ranked within fold later)
        np.savez(os.path.join(os.environ['NV_WORK'], f'mem_W_{S0}.npz'), **{f'{k}_{s}': o[('W', s)][j] for s in SEEDS for j, k in ((0, 'real'), (1, 'sim'))})
    else:
        np.savez(os.path.join(os.environ['NV_WORK'], f'own_{tg}_{S0}.npz'), **{f'{j}_{s}': o[(tg, s)][j] for s in SEEDS for j in (0, 1)})
print('done', MODE, round(time.time() - t0), 's')
