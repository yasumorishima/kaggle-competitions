"""Automatic local validation loop (own code; no public notebook code).

Question this loop answers (written before any run): for a candidate (feature bundle / model / knob), does it rank the
observational patients better than the current best, on the SAME folds and seeds (paired), by more than the noise width;
and does it at least not lose on the proxies of the trial half (the trial half itself cannot be measured: no trial
patient is in the training data). The public LB is never used here (35%, 2 decimals, ~320 patients: pure noise at
the +-0.005 scale). Submissions are decided by a person, not by this loop.

What is measured, for every candidate, on 5 folds x REPS repeats (seeds SEED0..SEED0+REPS-1, the same for all):
  obs   Harrell's C over all observational OOF predictions (real record days)  = what the observational half measures
  P1    C on the trial-like subset (first ECOG <= 1, no chemotherapy partner, ECOG/QS/VS records present; 742 patients)
        PROXY of the trial half (inclusion criteria and complete records of a protocol)
  P2    C over all patients when the validation patients' questionnaires in [57, 99] are moved to day 56+U{-7..7}
        (8-weekly protocol schedule), model trained on the real days as in the test
        PROXY of the trial half (protocol visit schedule)
  P12   P2 restricted to the trial-like subset (both proxies at once)
  proxy score = 0.5*obs + 0.5*P12   (a stand-in for 0.5*C(obs) + 0.5*C(trial); a PROXY, not the score)
Paired differences against the reference (current best): mean over repeats, 95% CI from a patient bootstrap of the
repeat-averaged C difference (same bootstrap draws for every candidate), and the repeat-to-repeat t interval.
Verdict: 'gain' only when the bootstrap CI excludes 0 AND the difference is at least the noise width (the split-to-split
SD of the reference's C); 'loss' when the CI is below 0; otherwise 'noise'.
Alarms (a flagged candidate is never promoted): every patient predicted once per repeat, no NaN/inf, no exception,
constant baseline C == 0.5, random baseline within 0.5 +- 0.05, C inside [0.45, 0.80].

Optuna (optional): searched on a SEARCH pool (2/3 of the patients, 5-fold CV, 2 repeats, own seeds), objective =
0.5*C(real) + 0.5*C(schedule-simulated) on the pool; the best trial is then CONFIRMED on the held-out third (train on
the pool, predict the held-out patients, paired vs the reference with a patient bootstrap) and on the full paired CV.
The number of trials is written next to the result. Only a confirmed trial can be promoted.

usage: python3 -I autocv.py <data_root> <request.json> <out_dir>
"""
import sys, os, json, time, hashlib, warnings, traceback
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from scipy.stats import rankdata, spearmanr
import lightgbm as lgb
from nvlib import (load_split, build_features, partB_features, partJ_features, partM_features, Prep, CoxL2, CoxPrior, WeibullAFT, WeibullPrior,
                   prior_penalty, pub_prior_mean, LogRankForest, lgb_cox_obj, B_VALUE, B_LEVEL, LONG_PREF)

AE_PREF = ('SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_')
COUNTS = ('SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT', 'pm_n', 'rad_n', 'sur_n')
DEFAULT = dict(feat='B', late='mean57', drop_shift=True, flags=True, members=['cox', 'wb', 'gb'], cox_l2=0.5,
               signs=True, prior_mult=3.0, kappa=0.0, gb_rounds=250, gb_leaves=5, gb_lr=0.02, gb_minleaf=40,
               rsf_trees=300, rsf_leaf=50, weights=None, extra=())


def recipe(r):
    x = dict(DEFAULT); x.update(r or {}); return x


def rhash(r):
    x = recipe(r)
    if not x['extra']: del x['extra']        # keeps the hashes of the versions measured before component J
    return hashlib.sha1(json.dumps(x, sort_keys=True).encode()).hexdigest()[:10]

# ---------------------------------------------------------------- fast weighted Harrell C (matrix form)

class CMat:
    """Harrell's C as lifelines.concordance_index(t, -risk, e), with optional patient weights (bootstrap counts)."""
    def __init__(self, t, e):
        t = np.asarray(t, float); e = np.asarray(e, int)
        self.M = ((e[:, None] == 1) & ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0)))
                  ).astype(np.float32)
    def K(self, r):
        r = np.asarray(r, float)
        d = r[:, None] - r[None, :]
        return self.M * ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
    def c(self, r, w=None):
        K = self.K(r)
        if w is None:
            den = self.M.sum(); return float(K.sum() / den) if den else 0.5
        w = np.asarray(w, np.float32)
        den = w @ self.M @ w
        return float(w @ K @ w / den) if den else 0.5

# ---------------------------------------------------------------- data and features

class Data:
    def __init__(self, root, sim_seed=100):
        base, tabs = load_split(root, 'train')
        self.base = base
        self.F0 = build_features(base, tabs)
        self.t = base['PROGRESSDAY'].values.astype(float); self.e = base['PROGRESS'].values.astype(int)
        rng = np.random.default_rng(sim_seed)
        jit = dict(zip(base['USUBJID'], rng.integers(-7, 8, len(base))))
        stabs = dict(tabs)
        for tb in ('QS1', 'QS2'):
            d = tabs[tb].copy(); m = (d['QSDAY'] >= 57) & (d['QSDAY'] <= 99)
            d.loc[m, 'QSDAY'] = 56 + d.loc[m, 'USUBJID'].map(jit).values
            stabs[tb] = d
        self.tabs, self.stabs = tabs, stabs
        self._cache = {}
        F0 = self.F0
        self.PX = ((F0['ecog_ECOG_first'] <= 1) & (F0['THERAPY4'] == 0) & F0['ecog_n'].notna() & F0['qs_n'].notna()
                   & F0['vs_n'].notna()).values
        self.F0s = build_features(base, stabs)
        J = partJ_features(base, tabs, F0.index)      # history before Day 0: the same frame under both schedules
        self.F0, self.F0s = self.F0.join(J), self.F0s.join(J)
        M = partM_features(self.F0); self.F0, self.F0s = self.F0.join(M), self.F0s.join(M)

    def frames(self, late):
        """(real, simulated-schedule) feature frames for a late-window mode; None = no component-B features."""
        if late not in self._cache:
            if late is None:
                self._cache[late] = (self.F0, self.F0s)
            else:
                self._cache[late] = (self.F0.join(partB_features(self.base, self.tabs, self.F0.index, late_mode=late)),
                                     self.F0s.join(partB_features(self.base, self.stabs, self.F0.index, late_mode=late)))
        return self._cache[late]


def columns(F, r):
    if r['feat'] == 'core0':   # cox0: clinical core incl. the record-timing summaries, no component B
        return [c for c in F.columns if not c.startswith(AE_PREF) and not c.endswith(('_n', 'lastday'))
                and c not in COUNTS[:4] + COUNTS[4:] and not c.startswith(('B_', 'J_', 'K_', 'M_'))]
    core = [c for c in F.columns if not c.startswith(AE_PREF) and not c.startswith(('B_', 'J_', 'K_', 'M_')) and not c.endswith(('_n', 'lastday'))
            and c not in COUNTS]
    cols = [c for c in core if not c.startswith(LONG_PREF)] + B_VALUE + B_LEVEL
    if r['drop_shift']:
        cols = [c for c in cols if not c.startswith(('B_qtc_', 'B_hr_')) and c not in ('AEACNRIB',)]
    cols += [c for p in (r.get('extra') or ()) for c in F.columns if c.startswith(p) and F[c].nunique() > 1]
    for c in r.get('drop', []) or []:
        cols = [x for x in cols if not x.startswith(c)]
    return [c for c in cols if c in F.columns]


rk = lambda v: rankdata(v) / len(v)


def fit_predict(r, Ftr, ttr, etr, Fvas, threads=1):
    """fit the recipe on the training frame, return the (rank-averaged) risk for each validation frame."""
    cols = columns(Ftr, r)
    p = Prep(r['flags']).fit(Ftr[cols])
    names = p.names()
    if r['signs'] or r['prior_mult'] != 1.0:
        pen, sg = prior_penalty(names, r['cox_l2'], r['prior_mult'])
        if not r['signs']:
            sg = np.zeros(len(names))
    else:
        pen, sg = np.full(len(names), r['cox_l2']), np.zeros(len(names))
    Xtr = p.transform(Ftr[cols])
    m0 = r['kappa'] * pub_prior_mean(names, p.sd)
    mem = {}
    if 'cox' in r['members']:
        if r['kappa'] or r['signs']:
            mem['cox'] = CoxPrior(pen, sg if r['signs'] else None, m0).fit(Xtr, ttr, etr)
        else:
            mem['cox'] = CoxL2(pen).fit(Xtr, ttr, etr)
    if 'wb' in r['members']:
        mem['wb'] = (WeibullPrior(pen, m0) if r['kappa'] else WeibullAFT(pen)).fit(Xtr, ttr, etr)
    if 'gb' in r['members']:
        prm = dict(objective=lgb_cox_obj(ttr, etr), learning_rate=r['gb_lr'], num_leaves=r['gb_leaves'],
                   min_data_in_leaf=r['gb_minleaf'], feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
                   lambda_l2=10.0, verbose=-1, seed=0, num_threads=threads)
        mem['gb'] = lgb.train(prm, lgb.Dataset(Ftr[cols].values), int(r['gb_rounds']))
    if 'rsf' in r['members']:
        mem['rsf'] = LogRankForest(int(r['rsf_trees']), min_leaf=int(r['rsf_leaf']), seed=0).fit(Xtr, ttr, etr)
    w = r.get('weights') or {}
    out = []
    for Fva in Fvas:
        X = p.transform(Fva.reindex(columns=cols)); s = np.zeros(len(Fva))
        for k, m in mem.items():
            v = m.predict(Fva.reindex(columns=cols).values, raw_score=True) if k == 'gb' else m.predict(X)
            s = s + float(w.get(k, 1.0)) * (rk(v) if len(mem) > 1 else v)
        out.append(s)
    return out


def run_cv(D, r, seeds, idx=None, threads=4):
    """paired CV: returns per-repeat OOF arrays (real, sim) on the patients idx (default all) and alarm counts."""
    from joblib import Parallel, delayed
    r = recipe(r)
    FR, FS = D.frames(r['late'] if r['feat'] != 'core0' else None)
    idx = np.arange(len(D.t)) if idx is None else np.asarray(idx)
    jobs = []
    for s in seeds:
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(idx, D.e[idx])):
            jobs.append((s, idx[tr], idx[va]))

    def one(s, tr, va):
        try:
            a, b = fit_predict(r, FR.iloc[tr], D.t[tr], D.e[tr], [FR.iloc[va], FS.iloc[va]])
            return s, va, a, b, None
        except Exception:
            return s, va, None, None, traceback.format_exc()[-600:]
    res = Parallel(n_jobs=threads)(delayed(one)(*j) for j in jobs)
    oof = {s: (np.full(len(D.t), np.nan), np.full(len(D.t), np.nan), np.zeros(len(D.t), int)) for s in seeds}
    alarms = {'exceptions': 0, 'nonfinite': 0, 'count_mismatch': 0, 'errors': []}
    for s, va, a, b, err in res:
        if err:
            alarms['exceptions'] += 1; alarms['errors'].append(err); continue
        alarms['nonfinite'] += int((~np.isfinite(a)).sum() + (~np.isfinite(b)).sum())
        oof[s][0][va] = a; oof[s][1][va] = b; oof[s][2][va] += 1
    for s in seeds:
        cnt = oof[s][2][idx]
        alarms['count_mismatch'] += int((cnt != 1).sum())
    return oof, alarms


def metrics(D, CM, CMp, oof_real, oof_sim, idx=None, w=None, wp=None):
    """C on all (obs), trial-like subset (P1), schedule-simulated (P2), both (P12); NaN -> 0 so a NaN never hides."""
    a = np.nan_to_num(oof_real); b = np.nan_to_num(oof_sim)
    px = D.PX
    return dict(obs=CM.c(a, w), P1=CMp.c(a[px], wp), P2=CM.c(b, w), P12=CMp.c(b[px], wp))

# ---------------------------------------------------------------- one evaluation of a set of candidates

def evaluate(D, cands, ref, seeds, nboot, threads, log):
    CM = CMat(D.t, D.e); CMp = CMat(D.t[D.PX], D.e[D.PX])
    n = len(D.t); rng = np.random.default_rng(12345)
    W = rng.multinomial(n, np.full(n, 1 / n), size=nboot).astype(np.float32)   # same bootstrap draws for every version
    names = [ref] + [c for c in cands if c != ref]
    per = {}
    sanity = {'const': CM.c(np.zeros(n)), 'random': CM.c(np.random.default_rng(0).random(n))}
    for nm in names:
        t0 = time.time()
        oof, al = run_cv(D, cands[nm], seeds, threads=threads)
        reps = [metrics(D, CM, CMp, oof[s][0], oof[s][1]) for s in seeds]
        # repeat-averaged rank prediction for the bootstrap (each repeat's OOF ranks averaged)
        avg_r = np.mean([rk(np.nan_to_num(oof[s][0])) for s in seeds], 0)
        avg_s = np.mean([rk(np.nan_to_num(oof[s][1])) for s in seeds], 0)
        per[nm] = dict(reps=reps, oof=oof, alarms=al, avg_r=avg_r, avg_s=avg_s, sec=time.time() - t0)
        m = {k: np.mean([x[k] for x in reps]) for k in reps[0]}
        bad = [k for k, v in m.items() if not 0.45 <= v <= 0.80]
        al['out_of_range'] = bad
        log(f'{nm:14s} obs={m["obs"]:.4f} P1={m["P1"]:.4f} P2={m["P2"]:.4f} P12={m["P12"]:.4f} '
            f'alarms exc={al["exceptions"]} nonfinite={al["nonfinite"]} count={al["count_mismatch"]} range={bad} '
            f'{per[nm]["sec"]:.0f}s')
    # bootstrap of the repeat-averaged C per version (per-repeat C averaged under the same weights)
    px = D.PX
    def boot(nm):
        out = {k: np.zeros(nboot) for k in ('obs', 'P1', 'P2', 'P12')}
        Ks = {}
        for s in seeds:
            a = np.nan_to_num(per[nm]['oof'][s][0]); b = np.nan_to_num(per[nm]['oof'][s][1])
            Ks[s] = (CM.K(a), CMp.K(a[px]), CM.K(b), CMp.K(b[px]))
        for i in range(nboot):
            w = W[i]; wp = w[px]
            d1 = w @ CM.M @ w; d2 = wp @ CMp.M @ wp
            for s in seeds:
                Ka, Kap, Kb, Kbp = Ks[s]
                out['obs'][i] += (w @ Ka @ w) / d1 / len(seeds); out['P1'][i] += (wp @ Kap @ wp) / d2 / len(seeds)
                out['P2'][i] += (w @ Kb @ w) / d1 / len(seeds); out['P12'][i] += (wp @ Kbp @ wp) / d2 / len(seeds)
        return out
    B = {nm: boot(nm) for nm in names}
    for nm in names:
        for k in B[nm]:
            pass
    noise = {k: float(np.std([x[k] for x in per[ref]['reps']], ddof=1)) if len(seeds) > 1 else 0.0
             for k in ('obs', 'P1', 'P2', 'P12')}
    rows = []
    tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(len(seeds), 2.0)
    for nm in names:
        reps = per[nm]['reps']; al = per[nm]['alarms']
        row = dict(version=nm, hash=rhash(cands[nm]), reps=len(seeds), seeds=f'{seeds[0]}-{seeds[-1]}')
        for k in ('obs', 'P1', 'P2', 'P12'):
            v = np.array([x[k] for x in reps]); rv = np.array([x[k] for x in per[ref]['reps']])
            row[k] = round(float(v.mean()), 4)
            d = v - rv; bd = B[nm][k] - B[ref][k]
            row[f'd_{k}'] = round(float(d.mean()), 4)
            row[f'd_{k}_lo'] = round(float(np.quantile(bd, 0.025)), 4); row[f'd_{k}_hi'] = round(float(np.quantile(bd, 0.975)), 4)
            row[f'd_{k}_t'] = round(float(tq * d.std(ddof=1) / np.sqrt(len(d))), 4) if len(d) > 1 else 0.0
            if nm == ref:
                row[f'v_{k}'] = 'ref'
            elif row[f'd_{k}_lo'] > 0 and row[f'd_{k}'] >= noise[k]:
                row[f'v_{k}'] = 'gain'
            elif row[f'd_{k}_hi'] < 0:
                row[f'v_{k}'] = 'loss'
            else:
                row[f'v_{k}'] = 'noise'
        row['proxy_score'] = round(0.5 * row['obs'] + 0.5 * row['P12'], 4)
        row['spearman_ref'] = round(float(spearmanr(per[nm]['avg_r'], per[ref]['avg_r'])[0]), 4)
        flag = al['exceptions'] > 0 or al['nonfinite'] > 0 or al['count_mismatch'] > 0 or bool(al['out_of_range']) \
            or abs(sanity['const'] - 0.5) > 1e-9 or abs(sanity['random'] - 0.5) > 0.05
        row['alarm'] = 'FLAG' if flag else 'ok'
        row['exceptions'] = al['exceptions']; row['nonfinite'] = al['nonfinite']; row['count_mismatch'] = al['count_mismatch']
        row['sec'] = round(per[nm]['sec'])
        rows.append(row)
    return pd.DataFrame(rows), noise, sanity, per


def optuna_search(D, base_name, cands, space, trials, threads, log, seed=7, tpe_seed=7):
    """search on 2/3 of the patients (own CV seeds 9000+), confirm on the held-out third (paired vs the base)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n = len(D.t)
    pool, hold = train_test_split(np.arange(n), test_size=1 / 3, random_state=seed, stratify=D.e)
    CMf = CMat(D.t, D.e)
    base = recipe(cands[base_name])

    def objective(tr):
        r = dict(base)
        for k, sp in space.items():
            if sp[0] == 'float':
                r[k] = tr.suggest_float(k, sp[1], sp[2], log=len(sp) > 3 and sp[3] == 'log')
            elif sp[0] == 'int':
                r[k] = tr.suggest_int(k, sp[1], sp[2])
            elif sp[0] == 'cat':
                r[k] = tr.suggest_categorical(k, sp[1])
        oof, al = run_cv(D, r, [9000, 9001], idx=pool, threads=threads)
        if al['exceptions'] or al['nonfinite'] or al['count_mismatch']:
            return 0.0
        vals = []
        for s in (9000, 9001):
            a = np.nan_to_num(oof[s][0])[pool]; b = np.nan_to_num(oof[s][1])[pool]
            sub = CMat(D.t[pool], D.e[pool])
            vals.append(0.5 * sub.c(a) + 0.5 * sub.c(b))
        return float(np.mean(vals))
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=tpe_seed))   # pool split fixed (seed), search path varies per run
    st.enqueue_trial({k: base[k] for k in space})       # trial 0 = the base itself
    t0 = time.time()
    st.optimize(objective, n_trials=trials)
    log(f'optuna: {trials} trials in {time.time()-t0:.0f}s; base {st.trials[0].value:.4f} best {st.best_value:.4f} {st.best_params}')
    best = dict(base); best.update(st.best_params)
    # confirm on the held-out third: train on the pool, predict the held-out patients, paired patient bootstrap
    FR, FS = D.frames(best['late'] if best['feat'] != 'core0' else None)
    FRb, FSb = D.frames(base['late'] if base['feat'] != 'core0' else None)
    pb = fit_predict(best, FR.iloc[pool], D.t[pool], D.e[pool], [FR.iloc[hold], FS.iloc[hold]], threads)
    pr = fit_predict(base, FRb.iloc[pool], D.t[pool], D.e[pool], [FRb.iloc[hold], FSb.iloc[hold]], threads)
    CH = CMat(D.t[hold], D.e[hold]); rng = np.random.default_rng(54321)
    W = rng.multinomial(len(hold), np.full(len(hold), 1 / len(hold)), size=300).astype(np.float32)
    conf = {}
    for j, k in enumerate(('obs', 'P2')):
        Kb, Kr = CH.K(pb[j]), CH.K(pr[j])
        d = np.array([(w @ Kb @ w - w @ Kr @ w) / (w @ CH.M @ w) for w in W])
        conf[k] = dict(d=round(CH.c(pb[j]) - CH.c(pr[j]), 4), lo=round(float(np.quantile(d, 0.025)), 4),
                       hi=round(float(np.quantile(d, 0.975)), 4))
    log(f'optuna confirm on held-out third ({len(hold)} patients): {conf}')
    return best, dict(trials=trials, base_value=round(st.trials[0].value, 4), best_value=round(st.best_value, 4),
                      best_params=st.best_params, confirm=conf,
                      top=[dict(v=round(t.value, 4), p=t.params) for t in sorted(st.trials, key=lambda t: -t.value)[:5]])

# ---------------------------------------------------------------- main

def main():
    root, reqf, out = sys.argv[1], sys.argv[2], sys.argv[3]
    req = json.load(open(reqf, encoding='utf-8'))
    here = os.path.dirname(os.path.abspath(__file__))
    cfile = os.path.join(here, '..', 'autocv', 'candidates.json')
    table = json.load(open(cfile, encoding='utf-8'))
    cands = {c['name']: c['recipe'] for c in table['candidates']}
    os.makedirs(out, exist_ok=True)
    rid = str(req.get('id', 'local'))
    bestf = os.path.join(out, 'best.json')
    best = json.load(open(bestf)) if os.path.exists(bestf) else {'ref': table.get('ref', 'coxDE'), 'history': []}
    ref = req.get('ref') or best['ref']
    run = req.get('run', 'pending')
    ledger = os.path.join(out, 'ledger.tsv')   # .tsv: the repo ignores *.csv
    done = set()
    if os.path.exists(ledger):
        L = pd.read_csv(ledger, sep='\t'); done = set(L.loc[L['ref_hash'] == rhash(cands[ref]), 'hash'])
    if run == 'pending':
        names = [c['name'] for c in table['candidates'] if c.get('active', True) and rhash(c['recipe']) not in done]
    elif run == 'all':
        names = [c['name'] for c in table['candidates'] if c.get('active', True)]
    else:
        names = list(run)
    REPS = int(req.get('reps', 3)); SEED0 = int(req.get('seed0', 100)); seeds = list(range(SEED0, SEED0 + REPS))
    threads = int(req.get('threads', os.cpu_count() or 4)); nboot = int(req.get('nboot', 200))
    lines = []
    def log(s):
        print(s, flush=True); lines.append(s)
    t0 = time.time()
    D = Data(root)
    log(f'autocv run {rid}: ref={ref} candidates={names} reps={REPS} seeds={seeds} n={len(D.t)} events={D.e.sum()} '
        f'trial-like={int(D.PX.sum())}')
    opt = None
    ot = int(req.get('optuna_trials', 0))
    if ot > 0:
        space = req.get('optuna_space') or table.get('optuna_space')
        obase = req.get('optuna_base', ref)
        bestr, opt = optuna_search(D, obase, cands, space, ot, threads, log,
                                  tpe_seed=int(hashlib.sha1(rid.encode()).hexdigest()[:6], 16))
        oname = f'opt{rid}'
        cands[oname] = {k: v for k, v in bestr.items()}
        names.append(oname)
    sub = {k: cands[k] for k in [ref] + [x for x in names if x != ref]}
    df, noise, sanity, per = evaluate(D, sub, ref, seeds, nboot, threads, log)
    df.insert(0, 'run', rid); df.insert(1, 'date', time.strftime('%Y-%m-%d'))
    df['ref'] = ref; df['ref_hash'] = rhash(cands[ref])
    log(f'noise width (split-to-split SD of the reference C over {REPS} repeats): {noise}; sanity {sanity}')
    # promotion: gain on obs, not loss on P12, no alarm; an Optuna version also needs its held-out confirmation
    prom = None
    for _, r in df.iterrows():
        if r['version'] == ref or r['alarm'] != 'ok':
            continue
        if r['v_obs'] == 'gain' and r['v_P12'] != 'loss':
            if r['version'].startswith('opt') and not (opt and opt['confirm']['obs']['lo'] > 0):
                continue
            if prom is None or r['d_obs'] > prom[1]:
                prom = (r['version'], r['d_obs'])
    if prom and req.get('promote', 'yes') == 'yes':
        best['history'].append(dict(run=rid, old=best['ref'], new=prom[0], d_obs=prom[1], date=time.strftime('%Y-%m-%d')))
        best['ref'] = prom[0]
        if prom[0].startswith('opt'):
            table['candidates'].append(dict(name=prom[0], note=f'Optuna run {rid} (confirmed)', recipe=cands[prom[0]]))
            json.dump(table, open(cfile, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        log(f'PROMOTED: {prom[0]} becomes the reference (d_obs {prom[1]:+.4f})')
    else:
        log('no promotion: nothing passed (gain on obs beyond the noise width, P12 not a loss, no alarm)')
    df.to_csv(os.path.join(out, f'run-{rid}.tsv'), sep='\t', index=False)
    md = [f'# autocv run {rid} ({time.strftime("%Y-%m-%d")}) ref={ref} reps={REPS} seeds={seeds[0]}-{seeds[-1]}', '',
          'd = paired difference vs the reference (mean over repeats) [patient-bootstrap 95% CI] verdict. '
          'P1/P2/P12 are PROXIES of the trial half, not the trial half.', '',
          '| version | obs | d obs | d P1 | d P2 | d P12 | proxy score | Spearman vs ref | alarm |', '|---|---|---|---|---|---|---|---|---|']
    f = lambda r, k: f"{r['d_'+k]:+.4f} [{r['d_'+k+'_lo']:+.4f},{r['d_'+k+'_hi']:+.4f}] {r['v_'+k]}"
    for _, r in df.iterrows():
        md.append(f"| {r['version']} | {r['obs']:.4f} | {f(r,'obs')} | {f(r,'P1')} | {f(r,'P2')} | {f(r,'P12')} | "
                  f"{r['proxy_score']:.4f} | {r['spearman_ref']:.4f} | {r['alarm']} |")
    md += ['', 'noise width (split-to-split SD of the reference): ' + json.dumps({k: round(v, 4) for k, v in noise.items()}),
           'sanity: ' + json.dumps({k: round(v, 4) for k, v in sanity.items()})]
    if opt:
        md += ['', f"Optuna: {opt['trials']} trials (search pool 2/3, own seeds); base {opt['base_value']} best {opt['best_value']} "
               f"{json.dumps(opt['best_params'])}; held-out confirmation {json.dumps(opt['confirm'])}"]
    md += ['', 'promotion: ' + (f'{prom[0]} -> reference' if prom and req.get('promote', 'yes') == 'yes' else 'none')]
    open(os.path.join(out, f'run-{rid}.md'), 'w').write('\n'.join(md) + '\n')
    if os.path.exists(ledger):
        df = pd.concat([pd.read_csv(ledger, sep='\t'), df], ignore_index=True)
    df.to_csv(ledger, sep='\t', index=False)
    if opt:
        opt['recipe'] = cands[f'opt{rid}']
        json.dump(opt, open(os.path.join(out, f'optuna-{rid}.json'), 'w'), indent=1)
    best['last_run'] = rid; best['noise'] = noise
    json.dump(best, open(bestf, 'w'), indent=1)
    log(f'total {time.time()-t0:.0f}s')
    open(os.path.join(out, f'run-{rid}.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
