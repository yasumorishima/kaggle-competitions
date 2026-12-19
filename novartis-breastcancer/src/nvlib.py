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
    """median impute + missing flags + standardize, fit on train."""
    def fit(self, F):
        self.cols = [c for c in F.columns if F[c].nunique(dropna=True) > 1]
        self.med = F[self.cols].median()
        self.flag = [c for c in self.cols if F[c].isna().mean() > 0.05]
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

def _anchored(d, day, col, pref, worse=+1, pct=False):
    x = d[['USUBJID', day, col]].dropna()
    out = pd.DataFrame()
    if len(x) == 0:
        return out
    b = x[(x[day] >= -45) & (x[day] <= 14)].copy()
    b['_a'] = b[day].abs()
    base = b.sort_values(['USUBJID', '_a']).groupby('USUBJID')[col].first()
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


def partB_features(base, tabs, ids):
    parts = []
    t = tabs
    if 'ECOG' in t and len(t['ECOG']):
        a = _anchored(t['ECOG'], 'ECOGDAY', 'ECOG', 'B_ecog_', +1)
        if len(a):
            a['B_ecog_worse'] = (a['B_ecog_worstchg'] > 0).astype(float).where(a['B_ecog_worstchg'].notna())
            parts.append(a)
    if 'VS' in t and len(t['VS']):
        parts.append(_anchored(t['VS'], 'VSTESTDAY', 'WEIGHT', 'B_wt_', -1, pct=True))
        parts.append(_anchored(t['VS'], 'VSTESTDAY', 'HRTRATE', 'B_hr_', +1))
    if 'ECG' in t and len(t['ECG']):
        e = t['ECG'].copy(); e['QTCFTIME'] = e['QTCFTIME'].clip(300, 600)
        parts.append(_anchored(e, 'ECGDAY', 'QTCFTIME', 'B_qtc_', +1))
    if 'QS1' in t and len(t['QS1']):
        parts.append(_anchored(t['QS1'], 'QSDAY', 'SCORE1', 'B_ql_', -1))
        parts.append(_anchored(t['QS1'], 'QSDAY', 'SCORE2', 'B_fn_', -1))
        parts.append(_anchored(t['QS1'], 'QSDAY', 'SCORE3', 'B_sy_', +1))
    if 'QS2' in t and len(t['QS2']):
        parts.append(_anchored(t['QS2'], 'QSDAY', 'SCORE4', 'B_bsy_', +1))
        parts.append(_anchored(t['QS2'], 'QSDAY', 'SCORE5', 'B_bfn_', -1))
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
