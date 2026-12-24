# ---------------------------------------------------------------- nvlib_n2: nvlib_n + own feature groups for coxN2
# Built only from columns whose meaning the data description states (dates, PTMEDSET/PTMEDREAS/PTMEDBRESP, RADIOSET/
# RADIOLOC, SURGERY*, ECOG, VS, ECG, QS scores). No masked column (PTMEDNAM, METALOC*, RECSTATUS*, SOC/HLG/ATC codes)
# is read here. Every group uses a fixed day grid or fixed windows, so it does not depend on how often a patient was seen.
from nvlib_n import *          # noqa: F401,F403
from nvlib_n import SIGN_PRIOR
import numpy as np
import pandas as pd

Y = 365.25


def partR_features(base, tabs, ids):
    """R: prior-treatment timing from dates and stated settings (adjuvant/neoadjuvant = curative, 3 = other)."""
    f = pd.DataFrame(index=ids)
    m = tabs.get('PriorMED')
    has = lambda d: pd.Series(ids.isin(d['USUBJID']).astype(float), index=ids)
    if m is not None and len(m):
        m = m[m['USUBJID'].isin(ids)].copy()
        m['e'] = m['PTMEDENDDAY'].where(m['PTMEDENDDAY'].notna(), 0.0).clip(upper=0)
        m['s'] = m['PTMEDSTARTDAY'].fillna(m['e']).clip(upper=0)
        m['dur'] = (m['e'] - m['s']).clip(lower=0) / Y
        cur = m[m['PTMEDSET'].isin([1, 2])]
        f['R_cur_dur'] = cur.groupby('USUBJID')['dur'].sum().clip(upper=10).reindex(ids).fillna(0)
        f['R_cur_gap'] = np.log1p((-cur.groupby('USUBJID')['e'].max() / Y).reindex(ids))
        f['R_cur_early'] = has(cur[cur['e'] > -Y])               # relapse during / within 12 months of curative therapy
        last = m.sort_values(['USUBJID', 'e', 's']).groupby('USUBJID').last().reindex(ids)
        f['R_last_dur'] = last['dur'].clip(upper=8)
        f['R_last_prog'] = (last['PTMEDREAS'] == 1).astype(float).where(last['PTMEDREAS'].notna())
        f['R_last_resp'] = last['PTMEDBRESP'].isin([1, 2]).astype(float).where(last['PTMEDBRESP'].notna())
        f['R_adv_any'] = has(m[m['PTMEDSET'] == 3])
    r = tabs.get('PriorRAD')
    if r is not None and len(r):
        r = r.assign(e=r['RADIOENDDAY'].fillna(r['RADIOSTARTDAY']))
        f['R_rad_pall'] = has(r[(r['e'] > -120) & ((r['RADIOSET'] == 3) | (r['RADIOLOC'] != 2))])
    s = tabs.get('PriorSUR')
    if s is not None and len(s):
        g = s.groupby('USUBJID')['SURGERYDAY']
        f['R_sur_first'] = np.log1p((-g.min() / Y).clip(lower=0).reindex(ids))
        f['R_no_sur'] = g.min().reindex(ids).isna().astype(float)
    return f.astype(float)


def partE_features(base, tabs, ids):
    """E: within-patient ECG change (QTcF and ECG heart rate) from baseline to the cycle-1 day-15 window and to the
    last assessment after it. Changes only, not levels: the trial reads ECGs differently, a change cancels that."""
    f = pd.DataFrame(index=ids)
    e = tabs.get('ECG')
    if e is None or not len(e):
        return f
    e = e[e['USUBJID'].isin(ids)].copy(); e['QTCFTIME'] = e['QTCFTIME'].clip(300, 600)
    for col, k in (('QTCFTIME', 'qtc'), ('EGHEARTRAT', 'hr')):
        x = e[['USUBJID', 'ECGDAY', col]].dropna()
        b = x[(x['ECGDAY'] >= -45) & (x['ECGDAY'] <= 3)].assign(a=lambda d: d['ECGDAY'].abs())
        bs = b.sort_values(['USUBJID', 'a']).groupby('USUBJID')[col].first()
        w = x[(x['ECGDAY'] >= 8) & (x['ECGDAY'] <= 21)].assign(a=lambda d: (d['ECGDAY'] - 14).abs())
        ea = w.sort_values(['USUBJID', 'a']).groupby('USUBJID')[col].first()
        la = x[(x['ECGDAY'] >= 22) & (x['ECGDAY'] <= 99)].sort_values(['USUBJID', 'ECGDAY']).groupby('USUBJID')[col].last()
        f[f'E_{k}_early'] = (ea - bs).reindex(ids)
        f[f'E_{k}_late'] = (la - bs).reindex(ids)
    return f.astype(float)


def partV_features(base, tabs, ids):
    """V: baseline body size and blood pressure (record closest to Day 0 within [-45, 14])."""
    f = pd.DataFrame(index=ids)
    v = tabs.get('VS')
    if v is None or not len(v):
        return f
    b = v[(v['USUBJID'].isin(ids)) & (v['VSTESTDAY'] >= -45) & (v['VSTESTDAY'] <= 14)].copy()
    b['a'] = b['VSTESTDAY'].abs(); b = b.sort_values(['USUBJID', 'a'])
    b['BMI'] = b['WEIGHT'] / (b['HEIGHT'] / 100) ** 2
    first = lambda c: b.dropna(subset=[c]).groupby('USUBJID')[c].first().reindex(ids)
    f['V_bmi'] = first('BMI').clip(12, 60)
    f['V_obese'] = (f['V_bmi'] >= 30).astype(float).where(f['V_bmi'].notna())
    f['V_sbp'] = first('SYSBP'); f['V_dbp'] = first('DIABP')
    f['V_pp'] = f['V_sbp'] - f['V_dbp']
    return f.astype(float)


GRID = (28, 56, 99)


def _grid(d, day, col, ids, pct=False):
    """baseline (closest to 0 in [-45, 14]) and last-observation-carried-forward values on a fixed day grid."""
    x = d[d['USUBJID'].isin(ids)][['USUBJID', day, col]].dropna().sort_values(['USUBJID', day])
    b = x[(x[day] >= -45) & (x[day] <= 14)].assign(a=lambda q: q[day].abs())
    bs = b.sort_values(['USUBJID', 'a']).groupby('USUBJID')[col].first().reindex(ids)
    on = x[(x[day] >= 15) & (x[day] <= 99)]
    vals = []
    for g in GRID:
        lv = on[on[day] <= g + 3 * (g < 99)].groupby('USUBJID')[col].last().reindex(ids)
        vals.append(lv.fillna(bs))
    V = pd.concat(vals, axis=1)
    D = V.sub(bs, axis=0)
    if pct:
        D = D.div(bs, axis=0) * 100
    return D


def partT_features(base, tabs, ids):
    """T: time-averaged change from baseline on the grid 28/56/99 (LOCF) and deterioration at Day 99 (LOCF) by the
    clinically relevant margin: ECOG +1, weight -5 %, EORTC scores 10 points."""
    f = pd.DataFrame(index=ids)
    spec = [('ECOG', 'ECOGDAY', 'ECOG', 'ecog', +1, 1.0, False), ('VS', 'VSTESTDAY', 'WEIGHT', 'wt', -1, 5.0, True),
            ('QS1', 'QSDAY', 'SCORE1', 'ql', -1, 10.0, False), ('QS1', 'QSDAY', 'SCORE2', 'fn', -1, 10.0, False),
            ('QS1', 'QSDAY', 'SCORE3', 'sy', +1, 10.0, False), ('QS2', 'QSDAY', 'SCORE4', 'bsy', +1, 10.0, False),
            ('QS2', 'QSDAY', 'SCORE5', 'bfn', -1, 10.0, False)]
    for tb, day, col, k, worse, mcid, pct in spec:
        d = tabs.get(tb)
        if d is None or not len(d):
            continue
        D = _grid(d, day, col, ids, pct)
        f[f'T_{k}_auc'] = D.mean(axis=1)
        f[f'T_{k}_dec'] = (worse * D.iloc[:, 2] >= mcid).astype(float).where(D.iloc[:, 2].notna())
    return f.astype(float)


# clinical sign priors (+1 = higher value -> higher risk), fixed before any run
SIGN_PRIOR.update({'R_cur_early': +1, 'R_last_prog': +1, 'R_adv_any': +1, 'R_rad_pall': +1,
                   'T_ecog_auc': +1, 'T_wt_auc': -1, 'T_ql_auc': -1, 'T_fn_auc': -1, 'T_sy_auc': +1, 'T_bsy_auc': +1,
                   'T_bfn_auc': -1, 'T_ecog_dec': +1, 'T_wt_dec': +1, 'T_ql_dec': +1, 'T_fn_dec': +1, 'T_sy_dec': +1,
                   'T_bsy_dec': +1, 'T_bfn_dec': +1})
PARTS = {'R_': partR_features, 'E_': partE_features, 'V_': partV_features, 'T_': partT_features}
