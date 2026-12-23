"""Novartis breast cancer PFS: own feature builder, C-index, Cox models.

All decision code here is self-written (no public notebook code).
Used both locally (CV) and inside the Kaggle submission notebook (inlined).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

TABLES = ['VS', 'ECOG', 'ECG', 'QS1', 'QS2', 'PriorMED', 'PriorRAD', 'PriorSUR']

# ---------------------------------------------------------------- metric

def cindex(time, event, risk):
    """Harrell's C as lifelines.concordance_index(time, -risk, event)."""
    t = np.asarray(time, float); e = np.asarray(event, int); r = np.asarray(risk, float)
    num = 0.0; den = 0.0
    for i in np.where(e == 1)[0]:
        m = (t[i] < t) | ((t[i] == t) & (e == 0))
        if not m.any():
            continue
        d = r[i] - r[m]
        num += (d > 0).sum() + 0.5 * (d == 0).sum()
        den += m.sum()
    return num / den if den else 0.5


def score(df, risk):
    """Domain-stratified C (mean over STUDYTYPE present)."""
    out = []
    for s in sorted(df['STUDYTYPE'].unique()):
        m = (df['STUDYTYPE'] == s).values
        out.append(cindex(df['PROGRESSDAY'].values[m], df['PROGRESS'].values[m], np.asarray(risk)[m]))
    return float(np.mean(out))

# ---------------------------------------------------------------- features

def _agg_long(d, day, cols, pref):
    """first (closest to day 0 at/before baseline window), last, delta, slope, n."""
    d = d.sort_values(['USUBJID', day])
    g = d.groupby('USUBJID')
    out = pd.DataFrame(index=g.size().index)
    out[pref + 'n'] = g.size()
    out[pref + 'lastday'] = g[day].max()
    for c in cols:
        x = d[['USUBJID', day, c]].dropna()
        if len(x) == 0:
            continue
        gx = x.groupby('USUBJID')
        first = gx[c].first(); last = gx[c].last()
        out[pref + c + '_first'] = first
        out[pref + c + '_last'] = last
        out[pref + c + '_max'] = gx[c].max()
        out[pref + c + '_delta'] = last - first
        # slope per 30 days where span >= 14 days
        span = gx[day].max() - gx[day].min()
        sl = (last - first) / span.replace(0, np.nan) * 30
        out[pref + c + '_slope'] = sl.where(span >= 14)
    return out


def build_features(base, tabs):
    """base: train.csv/test.csv frame. tabs: dict name->frame."""
    X = base.set_index('USUBJID').copy()
    for c in ['PROGRESS', 'PROGRESSDAY']:
        if c in X:
            X = X.drop(columns=c)
    f = pd.DataFrame(index=X.index)
    keep = ['STUDYTYPE', 'ETHNIC', 'MENOSTAT', 'AGEGROUP', 'STAGEINIT', 'STAGEBSL', 'STAGEINITDAY', 'META', 'LOC',
            'HISTGRAD', 'AEACNRIB', 'SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT'] + \
           [f'METALOC{i}' for i in range(1, 7)] + [f'RECSTATUS{i}' for i in range(1, 4)] + \
           [f'THERAPY{i}' for i in range(1, 6)]
    for c in keep:
        f[c] = pd.to_numeric(X[c], errors='coerce') if c in X else np.nan
    f['HISTGRAD'] = f['HISTGRAD'].where(f['HISTGRAD'] < 90)
    f['ASIAN'] = (f['ETHNIC'] == 3).astype(float)
    f['n_metsites'] = f[[f'METALOC{i}' for i in range(1, 7)]].sum(axis=1)
    f['yrs_since_dx'] = -f['STAGEINITDAY'] / 365.25
    f['denovo'] = ((f['STAGEINIT'] == 8) | (f['yrs_since_dx'] < 0.5)).astype(float)
    f['dose_action'] = f['AEACNRIB'].notna().astype(float)
    f['endocrine_only'] = ((f['THERAPY4'] == 0)).astype(float)
    # all SOC/HLG/ATC columns (raw); tree models may use them
    for pre in ['SAESOC_', 'CTCSOC_', 'MHSOC_', 'CMATC_']:
        for c in [c for c in X.columns if c.startswith(pre)]:
            f[c] = pd.to_numeric(X[c], errors='coerce').fillna(0)

    ids = f.index
    def join(df):
        return df.reindex(ids)
    t = tabs
    if 'VS' in t and len(t['VS']):
        v = t['VS'].copy()
        v['BMI'] = v['WEIGHT'] / (v['HEIGHT'] / 100) ** 2
        a = join(_agg_long(v, 'VSTESTDAY', ['HRTRATE', 'SYSBP', 'DIABP', 'WEIGHT', 'BMI'], 'vs_'))
        a['vs_wt_pct'] = a['vs_WEIGHT_delta'] / a['vs_WEIGHT_first'] * 100
        f = f.join(a)
    if 'ECOG' in t and len(t['ECOG']):
        f = f.join(join(_agg_long(t['ECOG'], 'ECOGDAY', ['ECOG'], 'ecog_')))
    if 'ECG' in t and len(t['ECG']):
        e = t['ECG'].copy()
        e['QTCFTIME'] = e['QTCFTIME'].clip(300, 600)
        f = f.join(join(_agg_long(e, 'ECGDAY', ['QTCFTIME', 'EGHEARTRAT'], 'ecg_')))
    if 'QS1' in t and len(t['QS1']):
        f = f.join(join(_agg_long(t['QS1'], 'QSDAY', ['SCORE1', 'SCORE2', 'SCORE3'], 'qs_')))
    if 'QS2' in t and len(t['QS2']):
        f = f.join(join(_agg_long(t['QS2'], 'QSDAY', ['SCORE4', 'SCORE5'], 'qs2_')))
    if 'PriorMED' in t:
        m = t['PriorMED'].copy()
        g = m.groupby('USUBJID')
        a = pd.DataFrame(index=g.size().index)
        a['pm_n'] = g.size()
        a['pm_nclass'] = g['PTMEDNAM'].nunique()
        for k in range(1, 7):
            a[f'pm_cls{k}'] = g['PTMEDNAM'].apply(lambda s, k=k: float((s == k).any()))
        a['pm_prog'] = g['PTMEDREAS'].apply(lambda s: float((s == 1).any()))
        a['pm_bestPD'] = g['PTMEDBRESP'].apply(lambda s: float((s == 4).any()))
        a['pm_other_setting'] = g['PTMEDSET'].apply(lambda s: float((s == 3).any()))
        a['pm_last_end'] = g['PTMEDENDDAY'].max()
        a['pm_ongoing'] = g.apply(lambda d: float((d['PTMEDENDDAY'].isna() & d['PTMEDSTARTDAY'].notna()).any()), include_groups=False)
        a = join(a)
        a['pm_n'] = a['pm_n'].fillna(0)
        f = f.join(a)
        f['dfi_yrs'] = (-f['pm_last_end'] / 365.25)
    if 'PriorRAD' in t:
        r = t['PriorRAD']; g = r.groupby('USUBJID')
        a = pd.DataFrame({'rad_n': g.size(), 'rad_brain': g['RADIOLOC'].apply(lambda s: float((s == 3).any())),
                          'rad_other': g['RADIOSET'].apply(lambda s: float((s == 3).any()))})
        a = join(a); a['rad_n'] = a['rad_n'].fillna(0); f = f.join(a)
    if 'PriorSUR' in t:
        s = t['PriorSUR']; g = s.groupby('USUBJID')
        a = pd.DataFrame({'sur_n': g.size(), 'sur_resid': g['SURGERYRESIDIS'].apply(lambda x: float((x == 1).any()))})
        a = join(a); a['sur_n'] = a['sur_n'].fillna(0); f = f.join(a)
    return f.astype(float)


def load_split(root, split):
    base = pd.read_csv(f'{root}/{split}.csv')
    tabs = {}
    for t in TABLES:
        try:
            tabs[t] = pd.read_csv(f'{root}/{split}/{t}.csv')
        except FileNotFoundError:
            tabs[t] = pd.DataFrame(columns=['USUBJID'])
    return base, tabs

# ---------------------------------------------------------------- Cox (own)

def _cox_nll(beta, X, t, e, l2):
    """Breslow negative partial log-lik + l2, with gradient. X sorted by time desc."""
    eta = X @ beta
    eta = eta - eta.max()
    w = np.exp(eta)
    cw = np.cumsum(w)                     # risk set sums (time desc order)
    cwx = np.cumsum(w[:, None] * X, axis=0)
    # ties: use the last index within each tied time group (largest risk set)
    ll = np.sum(e * (eta - np.log(cw[t_last_idx(t)])))
    idx = t_last_idx(t)
    grad = (e[:, None] * (X - cwx[idx] / cw[idx][:, None])).sum(0)
    n = e.sum()
    return -ll / n + np.sum(l2 * beta * beta), -grad / n + 2 * l2 * beta


_cache = {}
def t_last_idx(t):
    key = id(t)
    if key in _cache:
        return _cache[key]
    # t sorted descending; for each i the last position j with t[j] == t[i]
    n = len(t); idx = np.empty(n, int)
    j = n - 1
    for i in range(n - 1, -1, -1):
        if i < n - 1 and t[i] != t[i + 1]:
            j = i
        idx[i] = j
    _cache.clear(); _cache[key] = idx
    return idx


class Prep:
    """median impute + missing flags + standardize, fit on train. flags=False: no missing-value indicators."""
    def __init__(self, flags=True):
        self.use_flags = flags
    def fit(self, F):
        self.cols = [c for c in F.columns if F[c].nunique(dropna=True) > 1]
        self.med = F[self.cols].median()
        self.flag = [c for c in self.cols if F[c].isna().mean() > 0.05] if self.use_flags else []
        Z = self._raw(F)
        self.mu = Z.mean(0); self.sd = Z.std(0); self.sd[self.sd == 0] = 1
        return self
    def _raw(self, F):
        A = F.reindex(columns=self.cols).fillna(self.med)
        M = F.reindex(columns=self.flag).isna().astype(float).add_suffix('_na')
        return pd.concat([A, M], axis=1).values
    def names(self):
        return list(self.cols) + [c + '_na' for c in self.flag]
    def transform(self, F):
        return np.clip((self._raw(F) - self.mu) / self.sd, -5, 5)


class CoxL2:
    """L2 Cox. signs: optional array (+1 coef>=0, -1 coef<=0, 0 free) per column."""
    def __init__(self, l2=0.05, signs=None):
        self.l2 = l2; self.signs = signs   # l2: scalar or per-column array
    def fit(self, X, t, e):
        o = np.argsort(-t, kind='stable')
        Xs, ts, es = X[o], t[o].astype(float), e[o].astype(float)
        _cache.clear()
        bounds = None
        if self.signs is not None:
            bounds = [(0, None) if s > 0 else (None, 0) if s < 0 else (None, None) for s in self.signs]
        r = minimize(_cox_nll, np.zeros(X.shape[1]), args=(Xs, ts, es, self.l2), jac=True, method='L-BFGS-B',
                     bounds=bounds)
        self.beta = r.x
        return self
    def predict(self, X):
        return X @ self.beta

# ---------------------------------------------------------------- LightGBM Cox objective (own)

def lgb_cox_obj(t, e):
    o = np.argsort(-t, kind='stable')
    ts = t[o].astype(float); es = e[o].astype(float)
    _cache.clear(); idx = t_last_idx(ts)
    inv = np.empty_like(o); inv[o] = np.arange(len(o))
    # event positions: for each event k, its risk set = sorted positions [0..idx[k]]
    def obj(preds, data):
        p = preds[o]; p = p - p.max(); w = np.exp(p)
        cw = np.cumsum(w)[idx]
        # a_i = sum over events k whose risk set includes i of 1/cw_k ; b_i likewise 1/cw_k^2
        # risk set of event k includes positions <= idx[k]; i in set iff pos(i) <= idx[k]
        ev = es / cw; ev2 = es / cw ** 2
        # accumulate from the end: for position i, sum over k with idx[k] >= i
        s1 = np.zeros(len(ts) + 1); s2 = np.zeros(len(ts) + 1)
        np.add.at(s1, idx, ev); np.add.at(s2, idx, ev2)
        a = np.cumsum(s1[::-1])[::-1][:len(ts)]; b = np.cumsum(s2[::-1])[::-1][:len(ts)]
        g = w * a - es
        h = w * a - w ** 2 * b
        h = np.maximum(h, 1e-6)
        return g[inv], h[inv]
    return obj


# ---------------------------------------------------------------- clinical sign priors (component A)
# Direction of effect on progression risk in HR+ advanced breast cancer, from general clinical
# knowledge (not from this data): +1 = higher value -> higher risk, -1 = higher value -> lower risk.
# Masked columns (METALOC*, RECSTATUS*, PTMEDNAM classes, SOC/ATC) carry no prior and stay free.
SIGN_PRIOR = {
    'STAGEBSL': +1, 'META': +1, 'n_metsites': +1, 'HISTGRAD': +1, 'THERAPY4': +1,
    'yrs_since_dx': -1, 'dfi_yrs': -1, 'pm_last_end': +1, 'STAGEINITDAY': +1,
    'pm_prog': +1, 'pm_bestPD': +1, 'pm_nclass': +1, 'pm_ongoing': +1,
    'ecog_ECOG_first': +1, 'ecog_ECOG_last': +1, 'ecog_ECOG_max': +1, 'ecog_ECOG_delta': +1, 'ecog_ECOG_slope': +1,
    'qs_SCORE1_first': -1, 'qs_SCORE1_last': -1, 'qs_SCORE1_max': -1,
    'qs_SCORE2_first': -1, 'qs_SCORE2_last': -1, 'qs_SCORE2_max': -1,
    'qs_SCORE3_first': +1, 'qs_SCORE3_last': +1, 'qs_SCORE3_max': +1,
    'qs2_SCORE4_first': +1, 'qs2_SCORE4_last': +1, 'qs2_SCORE4_max': +1,
    'qs2_SCORE5_first': -1, 'qs2_SCORE5_last': -1, 'qs2_SCORE5_max': -1,
    'vs_wt_pct': -1, 'vs_WEIGHT_delta': -1, 'vs_BMI_delta': -1,
    'sur_resid': +1, 'rad_brain': +1,
}


def signs_for(names):
    return np.array([SIGN_PRIOR.get(n, 0) for n in names], float)


def prior_penalty(names, l2, mult):
    """component A5: columns with a clinical sign prior keep l2; columns without a prior get l2*mult."""
    sg = signs_for(names)
    return np.where(sg != 0, l2, l2 * mult), sg


# ---------------------------------------------------------------- component B: on-treatment change in values (Day 0-99)
# Trial-invariant form: anchored windows (baseline = record closest to day 0 within [-45, 14];
# late = mean of records in [57, 99]; worst = most adverse value in [15, 99]) and value changes from
# baseline, not counts of records or record days. Patients without records in a window stay NaN (imputed + flag).

def _anchored(d, day, col, pref, worse=+1, pct=False, late_mode='mean57'):
    x = d[['USUBJID', day, col]].dropna()
    out = pd.DataFrame()
    if len(x) == 0:
        return out
    b = x[(x[day] >= -45) & (x[day] <= 14)].copy()
    b['_a'] = b[day].abs()
    base = b.sort_values(['USUBJID', '_a']).groupby('USUBJID')[col].first()
    if late_mode == 'last29':   # component F: latest on-treatment assessment after the first cycle, whatever the schedule
        late = x[(x[day] >= 29) & (x[day] <= 99)].sort_values(['USUBJID', day]).groupby('USUBJID')[col].last()
    else:
        late = x[(x[day] >= 57) & (x[day] <= 99)].groupby('USUBJID')[col].mean()
    on = x[(x[day] >= 15) & (x[day] <= 99)].groupby('USUBJID')[col]
    worst = on.max() if worse > 0 else on.min()
    out = pd.DataFrame({'base': base}).join(late.rename('late'), how='outer').join(worst.rename('worst'), how='outer')
    if pct:
        out[pref + 'chg'] = (out['late'] - out['base']) / out['base'] * 100
        out[pref + 'worstchg'] = (out['worst'] - out['base']) / out['base'] * 100
    else:
        out[pref + 'chg'] = out['late'] - out['base']
        out[pref + 'worstchg'] = out['worst'] - out['base']
    out[pref + 'base'] = out['base']; out[pref + 'late'] = out['late']
    return out[[pref + 'chg', pref + 'worstchg', pref + 'base', pref + 'late']]


def partB_features(base, tabs, ids, late_mode='mean57', qs_only=False):
    """late_mode='last29' (component F) takes the latest assessment in [29, 99] instead of the mean over [57, 99];
    with qs_only=True only the questionnaire tables (QS1/QS2) use it."""
    parts = []
    t = tabs
    lmo = 'mean57' if qs_only else late_mode
    def _anc(d, day, col, pref, worse=+1, pct=False):
        return _anchored(d, day, col, pref, worse, pct, late_mode if day == 'QSDAY' else lmo)
    if 'ECOG' in t and len(t['ECOG']):
        a = _anc(t['ECOG'], 'ECOGDAY', 'ECOG', 'B_ecog_', +1)
        if len(a):
            a['B_ecog_worse'] = (a['B_ecog_worstchg'] > 0).astype(float).where(a['B_ecog_worstchg'].notna())
            parts.append(a)
    if 'VS' in t and len(t['VS']):
        parts.append(_anc(t['VS'], 'VSTESTDAY', 'WEIGHT', 'B_wt_', -1, pct=True))
        parts.append(_anc(t['VS'], 'VSTESTDAY', 'HRTRATE', 'B_hr_', +1))
    if 'ECG' in t and len(t['ECG']):
        e = t['ECG'].copy(); e['QTCFTIME'] = e['QTCFTIME'].clip(300, 600)
        parts.append(_anc(e, 'ECGDAY', 'QTCFTIME', 'B_qtc_', +1))
    if 'QS1' in t and len(t['QS1']):
        parts.append(_anc(t['QS1'], 'QSDAY', 'SCORE1', 'B_ql_', -1))
        parts.append(_anc(t['QS1'], 'QSDAY', 'SCORE2', 'B_fn_', -1))
        parts.append(_anc(t['QS1'], 'QSDAY', 'SCORE3', 'B_sy_', +1))
    if 'QS2' in t and len(t['QS2']):
        parts.append(_anc(t['QS2'], 'QSDAY', 'SCORE4', 'B_bsy_', +1))
        parts.append(_anc(t['QS2'], 'QSDAY', 'SCORE5', 'B_bfn_', -1))
    f = pd.DataFrame(index=ids)
    for p in parts:
        if len(p):
            f = f.join(p.reindex(ids))
    # dose adjustment and AE type as presence flags (not counts)
    X = base.set_index('USUBJID').reindex(ids)
    num = lambda c: pd.to_numeric(X[c], errors='coerce') if c in X else pd.Series(np.nan, index=ids)
    f['B_dose_any'] = num('AEACNRIB').notna().astype(float)
    f['B_dose_2'] = (num('AEACNRIB') == 2).astype(float)
    f['B_ctc_any'] = (num('CTCCOUNT').fillna(0) > 0).astype(float)
    f['B_sae_any'] = (num('SAECOUNT').fillna(0) > 0).astype(float)
    for c in ['CTCSOC_7', 'CTCSOC_1', 'CTCSOC_16', 'CTCSOC_2', 'SAESOC_2', 'SAESOC_7']:
        f['B_' + c] = (num(c).fillna(0) > 0).astype(float)
    return f.astype(float)


# clinical sign priors for component B (+1 = worsening value -> higher risk)
SIGN_PRIOR.update({
    'B_ecog_chg': +1, 'B_ecog_worstchg': +1, 'B_ecog_worse': +1,
    'B_wt_chg': -1, 'B_wt_worstchg': -1,
    'B_ql_chg': -1, 'B_ql_worstchg': -1, 'B_fn_chg': -1, 'B_fn_worstchg': -1,
    'B_sy_chg': +1, 'B_sy_worstchg': +1, 'B_bsy_chg': +1, 'B_bsy_worstchg': +1,
    'B_bfn_chg': -1, 'B_bfn_worstchg': -1,
    'B_ecog_base': +1, 'B_ecog_late': +1, 'B_ql_base': -1, 'B_ql_late': -1, 'B_fn_base': -1, 'B_fn_late': -1,
    'B_sy_base': +1, 'B_sy_late': +1, 'B_bsy_base': +1, 'B_bsy_late': +1, 'B_bfn_base': -1, 'B_bfn_late': -1,
})
B_LEVEL = [f'B_{k}_{w}' for k in ('ecog', 'wt', 'hr', 'qtc', 'ql', 'fn', 'sy', 'bsy', 'bfn') for w in ('base', 'late')]
LONG_PREF = ('vs_', 'ecog_', 'ecg_', 'qs_', 'qs2_')   # record-timing-dependent first/last/max/delta/slope summaries
B_VALUE = ['B_ecog_chg', 'B_ecog_worstchg', 'B_ecog_worse', 'B_wt_chg', 'B_wt_worstchg', 'B_hr_chg', 'B_hr_worstchg',
           'B_qtc_chg', 'B_qtc_worstchg', 'B_ql_chg', 'B_ql_worstchg', 'B_fn_chg', 'B_fn_worstchg', 'B_sy_chg',
           'B_sy_worstchg', 'B_bsy_chg', 'B_bsy_worstchg', 'B_bfn_chg', 'B_bfn_worstchg']
B_AE = ['B_dose_any', 'B_dose_2', 'B_ctc_any', 'B_sae_any', 'B_CTCSOC_7', 'B_CTCSOC_1', 'B_CTCSOC_16', 'B_CTCSOC_2',
        'B_SAESOC_2', 'B_SAESOC_7']


# ---------------------------------------------------------------- component C: own Weibull AFT (L2) for rank blending

class WeibullAFT:
    """log T = mu + X b + sigma W, W ~ standard min-extreme-value. L2 (scalar or per column) on b.
    predict() returns risk = -X b (higher = earlier progression)."""
    def __init__(self, l2=0.5):
        self.l2 = l2
    def fit(self, X, t, e):
        lt = np.log(t.astype(float)); e = e.astype(float); n, p = X.shape
        l2 = np.broadcast_to(np.asarray(self.l2, float), (p,))
        def f(th):
            b, mu, ls = th[:p], th[p], th[p + 1]
            s = np.exp(ls); z = (lt - mu - X @ b) / s
            ez = np.exp(np.clip(z, -50, 50))
            nll = -(e * (z - ls) - ez).sum() / e.sum() + np.sum(l2 * b * b)
            dz = -(e - ez) / e.sum()                  # d nll / dz
            gb = (dz * (-1 / s)) @ X + 2 * l2 * b
            gmu = (dz * (-1 / s)).sum()
            gls = (dz * (-z)).sum() + e.sum() / e.sum()
            return nll, np.concatenate([gb, [gmu, gls]])
        th0 = np.zeros(p + 2); th0[p] = lt.mean()
        r = minimize(f, th0, jac=True, method='L-BFGS-B')
        self.beta = r.x[:p]; self.mu = r.x[p]; self.sigma = np.exp(r.x[p + 1])
        return self
    def predict(self, X):
        return -(X @ self.beta)


# ---------------------------------------------------------------- component D: published prognostic factors as prior means
# log hazard ratio per raw unit of each column, from the published prognostic literature on (HR+) advanced/metastatic
# breast cancer (not from this data). Used as the centre of the L2 penalty (penalty = l2 * (b - kappa * m)^2 on the
# standardized scale, m = logHR * sd) instead of shrinking to 0. Masked receptor columns are identified by prevalence
# only (no outcome used): RECSTATUS3 98% positive = ER, RECSTATUS2 87% = PR, RECSTATUS1 3% = HER2; METALOC3 (1%) = brain.
# Sources (memo has full references):
#  [L08] Largillier et al., Ann Oncol 2008 (1038 MBC: ER-, PS, number of sites, brain/liver, short DFI, grade)
#  [Lo15] Lobbezoo et al., Br J Cancer 2015 (de novo better than recurrent; short DFI worst)
#  [ABC5] Cardoso et al., ESO-ESMO ABC5, Ann Oncol 2020 (endocrine resistance, chemo for visceral crisis, line of therapy)
#  [R10] Rakha et al., Breast Cancer Res 2010 (histological grade); [B15] Bae et al., BMC Cancer 2015 (PR-negative)
#  [Q09] Quinten et al., Lancet Oncol 2009 (baseline QoL / physical functioning prognostic, ~HR 0.9 per 10 points)
#  [D80] Dewys et al., Am J Med 1980 (weight loss); [P16] Partridge et al., JCO 2016 (young age)
#  [S18] Slamon et al., JCO 2018 MONALEESA-3 (first vs second line); [Bu21] Burris et al., Br J Cancer 2021
#        (ribociclib dose reduction does not change PFS -> no prior on dose columns)
PUB_LOGHR = {
    'AGEGROUP': -0.05,                    # per age bracket, younger worse [P16]
    'META': +0.30, 'STAGEBSL': +0.10,     # metastatic vs locally advanced only [L08]
    'HISTGRAD': +0.20,                    # per grade [R10, L08]
    'RECSTATUS3': -0.50,                  # ER positive [L08]
    'RECSTATUS2': -0.30,                  # PR positive [B15]
    'RECSTATUS1': +0.20,                  # HER2 positive (CDK4/6i + ET not the standard partner) [ABC5]
    'n_metsites': +0.15,                  # per involved site [L08]
    'METALOC3': +0.40,                    # brain [L08]
    'denovo': -0.25,                      # de novo vs recurrent [Lo15]
    'yrs_since_dx': -0.03,                # per year from first diagnosis [Lo15]
    'dfi_yrs': -0.05,                     # per year since end of last prior systemic therapy [ABC5, Lo15]
    'THERAPY4': +0.30,                    # chemotherapy partner (visceral crisis / aggressive disease) [ABC5]
    'THERAPY1': +0.15,                    # fulvestrant partner (later line, endocrine resistance) [S18]
    'pm_prog': +0.30, 'pm_bestPD': +0.30, # progression on prior therapy (secondary/primary resistance) [ABC5, S18]
    'pm_nclass': +0.15,                   # per prior drug class (line of therapy) [S18]
    'sur_resid': +0.20, 'rad_brain': +0.40,
    'B_ecog_base': +0.30, 'B_ecog_late': +0.30, 'B_ecog_worstchg': +0.20, 'B_ecog_chg': +0.20,   # per ECOG point [L08]
    'B_ql_base': -0.01, 'B_ql_late': -0.01, 'B_fn_base': -0.01, 'B_fn_late': -0.01,              # per QoL point [Q09]
    'B_sy_base': +0.01, 'B_sy_late': +0.01,                                                      # per symptom point [Q09]
    'B_wt_chg': -0.03, 'B_wt_worstchg': -0.03,                                                   # per % weight change [D80]
}


def pub_prior_mean(names, sd):
    """prior mean of standardized coefficients: logHR per raw unit * raw sd (0 for columns without a source)."""
    return np.array([PUB_LOGHR.get(n, 0.0) * s for n, s in zip(names, np.asarray(sd, float))])


def _cox_nll_m(beta, X, t, e, l2, m):
    v, g = _cox_nll(beta, X, t, e, 0.0)
    d = beta - m
    return v + np.sum(l2 * d * d), g + 2 * l2 * d


class CoxPrior(CoxL2):
    """CoxL2 whose L2 penalty is centred at prior means m (standardized scale)."""
    def __init__(self, l2, signs, m):
        super().__init__(l2, signs); self.m = np.asarray(m, float)
    def fit(self, X, t, e):
        o = np.argsort(-t, kind='stable')
        Xs, ts, es = X[o], t[o].astype(float), e[o].astype(float)
        _cache.clear()
        bounds = None
        if self.signs is not None:
            bounds = [(0, None) if s > 0 else (None, 0) if s < 0 else (None, None) for s in self.signs]
        x0 = np.clip(self.m, *(np.array([[b[0] if b[0] is not None else -np.inf for b in bounds],
                                         [b[1] if b[1] is not None else np.inf for b in bounds]]))) if bounds else self.m
        r = minimize(_cox_nll_m, x0, args=(Xs, ts, es, self.l2, self.m), jac=True, method='L-BFGS-B', bounds=bounds)
        self.beta = r.x
        return self


class WeibullPrior(WeibullAFT):
    """Weibull AFT with L2 centred at -m * sigma (AFT coefficient = -Cox coefficient * sigma); sigma from a first fit."""
    def __init__(self, l2, m):
        super().__init__(l2); self.m = np.asarray(m, float)
    def fit(self, X, t, e):
        WeibullAFT.fit(self, X, t, e)
        b0 = -self.m * self.sigma
        Xc = X; lt = np.log(t.astype(float)); e = e.astype(float); n, p = X.shape
        l2 = np.broadcast_to(np.asarray(self.l2, float), (p,))
        def f(th):
            b, mu, ls = th[:p], th[p], th[p + 1]
            s = np.exp(ls); z = (lt - mu - Xc @ b) / s
            ez = np.exp(np.clip(z, -50, 50))
            d = b - b0
            nll = -(e * (z - ls) - ez).sum() / e.sum() + np.sum(l2 * d * d)
            dz = -(e - ez) / e.sum()
            gb = (dz * (-1 / s)) @ Xc + 2 * l2 * d
            return nll, np.concatenate([gb, [(dz * (-1 / s)).sum(), (dz * (-z)).sum() + 1.0]])
        th0 = np.concatenate([self.beta, [self.mu, np.log(self.sigma)]])
        r = minimize(f, th0, jac=True, method='L-BFGS-B')
        self.beta = r.x[:p]; self.mu = r.x[p]; self.sigma = np.exp(r.x[p + 1])
        return self


def pub_index(F):
    """fixed published prognostic index (no fitting): sum of logHR * (median-imputed raw value)."""
    r = np.zeros(len(F))
    for c, b in PUB_LOGHR.items():
        if c in F:
            x = F[c].astype(float); r += b * x.fillna(x.median()).fillna(0).values
    return r


# ---------------------------------------------------------------- component E: own random survival forest (log-rank splits)
# Ishwaran et al., Ann Appl Stat 2008 (random survival forests): bootstrap trees, at each node mtry random columns,
# nsplit random thresholds per column, split maximising the log-rank statistic; leaf = Nelson-Aalen cumulative hazard;
# risk = ensemble mortality (sum of the ensemble cumulative hazard over the training event times). Own numpy code.

class LogRankForest:
    def __init__(self, n_trees=300, mtry=None, min_leaf=20, nsplit=10, seed=0):
        self.n_trees = n_trees; self.mtry = mtry; self.min_leaf = min_leaf; self.nsplit = nsplit; self.seed = seed

    def _logrank_best(self, X, ts, es, rng, feats):
        n = len(ts)
        u, first, inv = np.unique(ts, return_index=True, return_inverse=True)
        d = np.bincount(inv, weights=es)
        ev = d > 0
        if ev.sum() == 0:
            return None
        Y = (n - first).astype(float)
        best = (0.0, None, None)
        cand = []
        for j in feats:
            xv = X[:, j]
            uv = np.unique(xv)
            if len(uv) < 2:
                continue
            th = uv[:-1] if len(uv) - 1 <= self.nsplit else rng.choice(uv[:-1], self.nsplit, replace=False)
            for v in th:
                cand.append((j, v))
        if not cand:
            return None
        L = np.array([X[:, j] <= v for j, v in cand], float)            # k x n
        nl = L.sum(1)
        ok = (nl >= self.min_leaf) & (n - nl >= self.min_leaf)
        if not ok.any():
            return None
        L = L[ok]; cand = [c for c, o in zip(cand, ok) if o]
        U = len(u)
        cnt = np.zeros((L.shape[0], U)); dl = np.zeros((L.shape[0], U))
        for k in range(L.shape[0]):
            cnt[k] = np.bincount(inv, weights=L[k], minlength=U)
            dl[k] = np.bincount(inv, weights=L[k] * es, minlength=U)
        YL = np.cumsum(cnt[:, ::-1], axis=1)[:, ::-1]
        YL, dl, Yv, dv = YL[:, ev], dl[:, ev], Y[ev], d[ev]
        num = (dl - YL * dv / Yv).sum(1)
        q = YL / Yv
        var = (q * (1 - q) * (Yv - dv) / np.maximum(Yv - 1, 1) * dv).sum(1)
        stat = np.where(var > 1e-12, num * num / np.maximum(var, 1e-12), 0.0)
        k = int(np.argmax(stat))
        if stat[k] <= 0:
            return None
        return cand[k]

    def _leaf_value(self, ts, es):
        # Nelson-Aalen increments at the leaf's event times, weighted by the number of grid times >= each time
        u, first, inv = np.unique(ts, return_index=True, return_inverse=True)
        d = np.bincount(inv, weights=es); Y = len(ts) - first
        inc = d / Y
        w = len(self.grid) - np.searchsorted(self.grid, u, 'left')
        return float((inc * w).sum())

    def _build(self, X, t, e, rng):
        feat, thr, left, right, val = [], [], [], [], []
        stack = [(np.arange(len(t)), -1, 0)]
        p = X.shape[1]; mtry = self.mtry or max(1, int(np.ceil(np.sqrt(p))))
        while stack:
            idx, parent, side = stack.pop()
            node = len(feat)
            feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); val.append(0.0)
            if parent >= 0:
                (left if side == 0 else right)[parent] = node
            ts, es = t[idx], e[idx]
            sp = None
            if len(idx) >= 2 * self.min_leaf and es.sum() >= 2:
                o = np.argsort(ts, kind='stable'); idx, ts, es = idx[o], ts[o], es[o]
                sp = self._logrank_best(X[idx], ts, es, rng, rng.choice(p, mtry, replace=False))
            if sp is None:
                val[node] = self._leaf_value(ts, es)
                continue
            j, v = sp
            feat[node] = j; thr[node] = v
            m = X[idx, j] <= v
            stack.append((idx[~m], node, 1)); stack.append((idx[m], node, 0))
        return (np.array(feat), np.array(thr), np.array(left), np.array(right), np.array(val))

    def fit(self, X, t, e):
        rng = np.random.default_rng(self.seed)
        t = np.asarray(t, float); e = np.asarray(e, float)
        self.grid = np.unique(t[e == 1])
        n = len(t); self.trees = []
        for _ in range(self.n_trees):
            b = rng.integers(0, n, n)
            self.trees.append(self._build(X[b], t[b], e[b], rng))
        return self

    def predict(self, X):
        out = np.zeros(len(X))
        for feat, thr, left, right, val in self.trees:
            node = np.zeros(len(X), int)
            while True:
                f = feat[node]; inner = f >= 0
                if not inner.any():
                    break
                ii = np.where(inner)[0]
                go = X[ii, f[ii]] <= thr[node[ii]]
                node[ii] = np.where(go, left[node[ii]], right[node[ii]])
            out += val[node]
        return out / len(self.trees)


# ---------------------------------------------------------------- component F: metric-aligned and shift-weighted survival fits
# Harrell's C counts, for each event i, the pairs (i, j) with T_j > T_i: an event's weight in the metric is the size of
# its risk set. The Cox partial likelihood weights every event equally, so late events (small risk sets, few pairs in
# the metric) pull the coefficients as much as early ones. Component F re-weights the fit toward what the metric counts
# (event weights v_k = Y(t_k)/n, Gehan/Harrell weighting) and/or toward the target population (sample weights w_i from a
# domain classifier: train vs the unlabelled test patients of one STUDYTYPE). Own numpy code.

def _wcox_core(eta, ts, es, w, v):
    """weighted Breslow Cox on rows sorted by time desc: returns nll, d nll/d eta, diag hessian.
    w: sample weights (enter risk sets and event terms), v: event weights."""
    idx = t_last_idx(ts)
    eta = eta - eta.max(); ex = w * np.exp(eta)
    S = np.cumsum(ex)[idx]
    ew = v * w * es
    tot = ew.sum()
    nll = -np.sum(ew * (eta - np.log(S))) / tot
    s1 = np.zeros(len(ts) + 1); s2 = np.zeros(len(ts) + 1)
    np.add.at(s1, idx, ew / S); np.add.at(s2, idx, ew / S ** 2)
    a = np.cumsum(s1[::-1])[::-1][:len(ts)]; b = np.cumsum(s2[::-1])[::-1][:len(ts)]
    g = (ex * a - ew) / tot
    h = np.maximum((ex * a - ex ** 2 * b) / tot, 1e-9)
    return nll, g, h


def gehan_weights(t, e, power=1.0):
    """event weights proportional to the risk-set size at each time (what Harrell's C counts), mean 1 over events."""
    t = np.asarray(t, float)
    Y = len(t) - np.searchsorted(np.sort(t), t, 'left')
    v = (Y / len(t)) ** power
    e = np.asarray(e, float)
    return v / (v[e == 1].mean() if (e == 1).any() else 1.0)


class CoxW:
    """Cox with sample weights w, event weights v, L2 (per column) centred at m, optional sign bounds."""
    def __init__(self, l2, signs=None, m=None, w=None, v=None):
        self.l2 = l2; self.signs = signs; self.m = m; self.w = w; self.v = v
    def fit(self, X, t, e):
        n, p = X.shape
        w = np.ones(n) if self.w is None else np.asarray(self.w, float)
        v = np.ones(n) if self.v is None else np.asarray(self.v, float)
        m = np.zeros(p) if self.m is None else np.asarray(self.m, float)
        o = np.argsort(-t, kind='stable')
        Xs, ts, es, ws, vs = X[o], t[o].astype(float), e[o].astype(float), w[o], v[o]
        _cache.clear()
        l2 = np.broadcast_to(np.asarray(self.l2, float), (p,))
        def f(beta):
            nll, g, _ = _wcox_core(Xs @ beta, ts, es, ws, vs)
            d = beta - m
            return nll + np.sum(l2 * d * d), Xs.T @ g + 2 * l2 * d
        bounds = None
        if self.signs is not None:
            bounds = [(0, None) if s > 0 else (None, 0) if s < 0 else (None, None) for s in self.signs]
            x0 = np.array([min(max(mi, b[0] if b[0] is not None else -np.inf), b[1] if b[1] is not None else np.inf)
                           for mi, b in zip(m, bounds)])
        else:
            x0 = m.copy()
        self.beta = minimize(f, x0, jac=True, method='L-BFGS-B', bounds=bounds).x
        return self
    def predict(self, X):
        return X @ self.beta


def lgb_wcox_obj(t, e, w=None, v=None):
    """LightGBM objective: weighted Cox (sample weights w, event weights v)."""
    n = len(t)
    w = np.ones(n) if w is None else np.asarray(w, float)
    v = np.ones(n) if v is None else np.asarray(v, float)
    o = np.argsort(-t, kind='stable')
    ts = t[o].astype(float); es = e[o].astype(float); ws = w[o]; vs = v[o]
    inv = np.empty_like(o); inv[o] = np.arange(n)
    def obj(preds, data):
        _cache.clear()
        _, g, h = _wcox_core(preds[o], ts, es, ws, vs)
        tot = (vs * ws * es).sum()
        return (g * tot)[inv], (h * tot)[inv]
    return obj


class WeibullW(WeibullAFT):
    """Weibull AFT with sample weights w and L2 centred at b0 (AFT scale)."""
    def __init__(self, l2, b0=None, w=None):
        super().__init__(l2); self.b0 = b0; self.w = w
    def fit(self, X, t, e):
        lt = np.log(t.astype(float)); e = e.astype(float); n, p = X.shape
        w = np.ones(n) if self.w is None else np.asarray(self.w, float)
        b0 = np.zeros(p) if self.b0 is None else np.asarray(self.b0, float)
        l2 = np.broadcast_to(np.asarray(self.l2, float), (p,))
        den = (w * e).sum()
        def f(th):
            b, mu, ls = th[:p], th[p], th[p + 1]
            s = np.exp(ls); z = (lt - mu - X @ b) / s
            ez = np.exp(np.clip(z, -50, 50)); d = b - b0
            nll = -(w * (e * (z - ls) - ez)).sum() / den + np.sum(l2 * d * d)
            dz = -w * (e - ez) / den
            return nll, np.concatenate([(dz * (-1 / s)) @ X + 2 * l2 * d, [(dz * (-1 / s)).sum(), (dz * (-z)).sum() + (w * e).sum() / den]])
        th0 = np.zeros(p + 2); th0[:p] = b0; th0[p] = lt.mean()
        r = minimize(f, th0, jac=True, method='L-BFGS-B')
        self.beta = r.x[:p]; self.mu = r.x[p]; self.sigma = np.exp(r.x[p + 1])
        return self


def domain_weights(Xtr, Xtg, C=0.1, clip_q=0.99):
    """importance weights p_target(x)/p_train(x) for the training rows, from an L2 logistic domain classifier
    (train = 0, unlabelled target = 1), clipped at the clip_q quantile and scaled to mean 1. Also returns the ESS share."""
    from sklearn.linear_model import LogisticRegression
    Z = np.vstack([Xtr, Xtg]); y = np.r_[np.zeros(len(Xtr)), np.ones(len(Xtg))]
    clf = LogisticRegression(C=C, max_iter=2000, class_weight='balanced').fit(Z, y)
    lo = clf.decision_function(Xtr)
    w = np.exp(lo); w = np.minimum(w, np.quantile(w, clip_q)); w = w / w.mean()
    return w, float(w.sum() ** 2 / (w * w).sum() / len(w))


RECORDING_COUNTS = ['SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT']


def within_pct(F, cols, groups):
    """recording-sensitive counts as percentiles inside each group (STUDYTYPE): a trial records AEs, history and
    concomitant medication far more exhaustively than a registry, so only the within-study order is comparable."""
    out = pd.DataFrame(index=F.index)
    g = np.asarray(groups)
    for c in cols:
        x = F[c].fillna(0).values.astype(float); r = np.zeros(len(x))
        for s in np.unique(g):
            m = g == s
            r[m] = (pd.Series(x[m]).rank(method='average').values - 0.5) / m.sum()
        out['P_' + c] = r
    return out


# ---------------------------------------------------------------- component J: the prior-treatment course as a clinician reads it
# Same meaning in the registry and in a trial (history before Day 0, no visit schedule). Drug classes are masked; by
# duration only (no outcome used) class 5 is chemotherapy (median 86 days) and 1-4 are endocrine (median 3-5 years).
# Endocrine resistance follows the ESO-ESMO ABC definition: relapse within 2 years of adjuvant endocrine start = primary,
# later while on treatment or within 12 months of its end = secondary, otherwise sensitive.
def partJ_features(base, tabs, ids):
    f = pd.DataFrame(index=ids); Y = 365.25
    m = tabs.get('PriorMED')
    if m is not None and len(m):
        m = m[m['USUBJID'].isin(ids)].copy()
        m['s'], m['e'] = m['PTMEDSTARTDAY'], m['PTMEDENDDAY'].where(m['PTMEDENDDAY'].notna(), 0.0).clip(upper=0)
        m['s'] = m['s'].fillna(m['e']).clip(upper=0); m['dur'] = (m['e'] - m['s']).clip(lower=0) / Y
        et, ct = m[m['PTMEDNAM'] != 5], m[m['PTMEDNAM'] == 5]
        cnt = lambda d: d.groupby('USUBJID').size().reindex(ids).fillna(0)
        f['J_et_any'] = (cnt(et) > 0).astype(float); f['J_ct_any'] = (cnt(ct) > 0).astype(float)
        f['J_et_dur'] = et.groupby('USUBJID')['dur'].sum().clip(upper=12).reindex(ids).fillna(0)
        gap = (-et.groupby('USUBJID')['e'].max() / Y).reindex(ids)
        f['J_et_gap'] = np.log1p(gap)                                            # NaN = never had endocrine therapy
        first = (-et.groupby('USUBJID')['s'].min() / Y).reindex(ids)             # endocrine start to Day 0
        on = (gap <= 1.0)
        f['J_res_prim'] = (on & (first <= 2.5)).astype(float)
        f['J_res_sec'] = (on & (first > 2.5)).astype(float)
        f['J_sens'] = (gap > 1.0).astype(float)
        f['J_et_naive'] = (cnt(et) == 0).astype(float)
        f['J_et_switch'] = (et.groupby('USUBJID')['PTMEDNAM'].nunique().reindex(ids).fillna(0) > 1).astype(float)
        f['J_prog_et'] = (cnt(et[et['PTMEDREAS'] == 1]) > 0).astype(float)
        last = m.sort_values(['USUBJID', 'e', 's']).groupby('USUBJID').last().reindex(ids)
        f['J_last_dur'] = last['dur'].clip(upper=8)
        f['J_last_prog'] = (last['PTMEDREAS'] == 1).astype(float).where(last['PTMEDREAS'].notna())
        f['J_adv_lines'] = cnt(m[(m['PTMEDSET'] == 3) | ((m['PTMEDREAS'] == 1) & (m['e'] > -Y))]).clip(upper=3)
        f['J_ct_gap'] = np.log1p((-ct.groupby('USUBJID')['e'].max() / Y).reindex(ids))
        f['J_ct_recent'] = (cnt(ct[ct['e'] > -Y]) > 0).astype(float)
    r = tabs.get('PriorRAD')
    if r is not None and len(r):
        r = r.assign(e=r['RADIOENDDAY'].fillna(r['RADIOSTARTDAY']))
        has = lambda d: pd.Series(ids.isin(d['USUBJID']).astype(float), index=ids)
        f['J_rad_pall'] = has(r[(r['e'] > -120) & (r['RADIOLOC'] != 2)])          # palliative course just before the start
        f['J_rad_adj'] = has(r[(r['RADIOSET'] == 1) & (r['e'] <= -120)])
    s = tabs.get('PriorSUR')
    if s is not None and len(s):
        g = s.groupby('USUBJID')['SURGERYDAY']
        f['J_sur_first'] = np.log1p((-g.min() / Y).clip(lower=0).reindex(ids))
        f['J_sur_recent'] = (g.max().reindex(ids) > -Y / 2).astype(float)
        f['J_no_sur'] = g.min().reindex(ids).isna().astype(float)
    v = tabs.get('VS')
    if v is not None and len(v):
        b = v[(v['VSTESTDAY'] >= -45) & (v['VSTESTDAY'] <= 14)].copy()
        b['a'] = b['VSTESTDAY'].abs(); b = b.sort_values(['USUBJID', 'a'])
        b['BMI'] = b['WEIGHT'] / (b['HEIGHT'] / 100) ** 2
        for c in ('BMI', 'SYSBP'):
            f['J_' + c.lower()] = b.dropna(subset=[c]).groupby('USUBJID')[c].first().reindex(ids)
    return f.astype(float)


SIGN_PRIOR.update({'J_res_prim': +1, 'J_res_sec': +1, 'J_sens': -1, 'J_prog_et': +1, 'J_last_prog': +1, 'J_adv_lines': +1,
                   'J_et_gap': -1, 'J_ct_recent': +1, 'J_rad_pall': +1, 'J_ct_any': +1})


# ---------------------------------------------------------------- component M: which sites occur together
# Metastatic pattern as published for HR+ disease (bone-only favourable; liver with other sites, 3+ sites unfavourable).
# The sites are masked; identified without outcomes: METALOC2 = bone (65% of patients, 90% of those with recent radiotherapy
# to "other" sites), METALOC4 = liver by its known adverse course (used as liver since component D).
def partM_features(F):
    m = F[[f'METALOC{i}' for i in range(1, 7)]].fillna(0); n = m.sum(axis=1); b, l = m['METALOC2'] > 0, m['METALOC4'] > 0
    o = pd.DataFrame(index=F.index)
    o['M_bone_only'] = b & (n == 1); o['M_no_site'] = n == 0; o['M_ge3'] = n >= 3; o['M_liver_multi'] = l & (n >= 2)
    o['M_nonbone_visc'] = ~b & (n >= 1); o['M_denovo_bone'] = (F['denovo'] > 0) & b & (n == 1)
    o['M_liver_pre'] = l & (F['pm_prog'].fillna(0) > 0)
    return o.astype(float)
