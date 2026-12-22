"""Paired test of component G (tabmember.py) against coxDE on the same folds and seeds.

    python3 -I cv_tab.py <data_root> <tab.npz> <out.json> [g.npz]

With g.npz (coxG's member on the same seeds) the reference is coxG = coxDE + 2 x g, and the tested member joins it.

Question: does a TabPFN regression on RMST pseudo-values add ranking information to coxDE (obs), without losing on the
two proxies of the trial half (P1 trial-like patients, P2/P12 protocol questionnaire schedule)? Fixed before looking:
the member joins the rank average with weight 1 (like the other four) and, as the second form, weight 2; controls are
the member with shuffled predictions (must not gain) and a ridge on the same pseudo-values (target without TabPFN).
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold
from autocv import CMat, Data, Prep, columns, metrics, recipe, rk, run_cv
from tabmember import pseudo_rmst

D = Data(sys.argv[1]); Z = np.load(sys.argv[2]); n = len(D.t)
G = np.load(sys.argv[4]) if len(sys.argv) > 4 else None       # row names below keep 'DE' for the reference
seeds = sorted(int(k.split('_')[1]) for k in Z.files if k.startswith('real_') and np.isfinite(Z[k]).all())
r = recipe({'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf']})
ref, al = run_cv(D, r, seeds, threads=int(os.environ.get('NV_THREADS', '2')))
FR, FS = D.frames(r['late']); cols = columns(FR, r)
CM, CMp = CMat(D.t, D.e), CMat(D.t[D.PX], D.e[D.PX])
folds = {s: list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), D.e)) for s in seeds}


def fold_rank(v, s):                       # run_cv ranks every member inside its validation fold; do the same here
    o = np.zeros(n)
    for _, va in folds[s]:
        o[va] = rk(v[va])
    return o


def ridge(s):
    a, b = np.zeros(n), np.zeros(n)
    for tr, va in folds[s]:
        tau = np.quantile(D.t[tr][D.e[tr] == 1], 0.7); y = pseudo_rmst(D.t[tr], D.e[tr], tau); y = (y - y.mean()) / y.std()
        p = Prep(True).fit(FR[cols].iloc[tr]); X = p.transform(FR[cols].iloc[tr])
        w = np.linalg.solve(X.T @ X + 300 * np.eye(X.shape[1]), X.T @ y)
        a[va], b[va] = -p.transform(FR[cols].iloc[va]) @ w, -p.transform(FS[cols].iloc[va]) @ w
    return a, b


rng = np.random.default_rng(1); W = rng.multinomial(n, np.full(n, 1 / n), size=300).astype(np.float32)
vers = {k: {} for k in ('coxDE', 'tab_alone', 'DE+tab1', 'DE+tab2', 'DE+shuffled1', 'DE+ridge1')}
for s in seeds:
    a, b = ref[s][0], ref[s][1]
    if G is not None:
        a, b = a + 2 * fold_rank(G[f'real_{s}'], s), b + 2 * fold_rank(G[f'sim_{s}'], s)
    ta, tb = fold_rank(Z[f'real_{s}'], s), fold_rank(Z[f'sim_{s}'], s)
    ra, rb = ridge(s); ra, rb = fold_rank(ra, s), fold_rank(rb, s)
    pm = rng.permutation(n); sh = fold_rank(ta[pm], s)
    for k, v in (('coxDE', (a, b)), ('tab_alone', (ta, tb)), ('DE+tab1', (a + ta, b + tb)), ('DE+tab2', (a + 2 * ta, b + 2 * tb)),
                 ('DE+shuffled1', (a + sh, b + sh)), ('DE+ridge1', (a + ra, b + rb))):
        vers[k][s] = v
out = {'reference': 'coxG' if G is not None else 'coxDE', 'seeds': seeds, 'alarms': {k: v for k, v in al.items() if k != 'errors'}, 'rows': {}}
base = {s: metrics(D, CM, CMp, *vers['coxDE'][s]) for s in seeds}
boot = lambda v: np.mean([[(w @ K @ w) / (w @ CM.M @ w) for w in W] for K in (CM.K(v[s][0]) for s in seeds)], 0)
B0 = boot(vers['coxDE'])
for k, v in vers.items():
    m = [metrics(D, CM, CMp, *v[s]) for s in seeds]
    d = {q: [round(m[i][q] - base[s][q], 4) for i, s in enumerate(seeds)] for q in m[0]}
    bd = boot(v) - B0
    out['rows'][k] = {'C': {q: round(float(np.mean([x[q] for x in m])), 4) for q in m[0]},
                      'd': {q: round(float(np.mean(d[q])), 4) for q in d}, 'd_obs_by_seed': d['obs'],
                      'obs_ci': [round(float(x), 4) for x in np.quantile(bd, [.025, .975])],
                      'rho': round(float(np.mean([spearmanr(v[s][0], vers['coxDE'][s][0])[0] for s in seeds])), 3)}
    print(k, json.dumps(out['rows'][k]))
json.dump(out, open(sys.argv[3], 'w'), indent=1)
