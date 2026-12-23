"""Paired test of a feature block on top of coxG (coxDE + 2 x TabPFN), same folds and seeds.

    python3 -I cv_feat.py <data_root> <g.npz> <g_with_block.npz> <column prefixes, comma separated> <out.json>

Rows: block in the four own members only, in the TabPFN member only, in both (= the version that would be submitted),
and in both with the block's rows shuffled in the own members (control, must not gain).
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold
from autocv import CMat, Data, metrics, recipe, rk, run_cv

D = Data(sys.argv[1]); G, H = np.load(sys.argv[2]), np.load(sys.argv[3]); pre = sys.argv[4].split(','); n = len(D.t)
seeds = sorted(int(k.split('_')[1]) for k in H.files if k.startswith('real_') and np.isfinite(H[k]).all() and k in G.files)
base = {'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf']}; th = int(os.environ.get('NV_THREADS', '4'))
ref, a0 = run_cv(D, base, seeds, threads=th); new, a1 = run_cv(D, dict(base, extra=pre), seeds, threads=th)
cols = [c for c in D.F0 if c.startswith(tuple(pre))]; pm = np.random.default_rng(3).permutation(n); keep = (D.F0, D.F0s)
D.F0, D.F0s = [F.assign(**{c: F[c].values[pm] for c in cols}) for F in keep]; D._cache = {}
shf, a2 = run_cv(D, dict(base, extra=pre), seeds, threads=th)
CM, CMp = CMat(D.t, D.e), CMat(D.t[D.PX], D.e[D.PX])


def fr(v, s):
    o = np.zeros(n)
    for _, va in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), D.e):
        o[va] = rk(v[va])
    return o


def mix(o, Z):
    return {s: tuple(o[s][j] + 2 * fr(Z[f'{k}_{s}'], s) for j, k in enumerate(('real', 'sim'))) for s in seeds}


V = {'coxG': mix(ref, G), 'own4': mix(new, G), 'tab': mix(ref, H), 'both': mix(new, H), 'shuffled_own4': mix(shf, G)}
W = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=400).astype(np.float32); wp = W[:, D.PX]


def boot(v, j, C, w, ix):
    return np.mean([[(x @ K @ x) / (x @ C.M @ x) for x in w] for K in (C.K(v[s][j][ix]) for s in seeds)], 0)


al = np.ones(n, bool); B0 = (boot(V['coxG'], 0, CM, W, al), boot(V['coxG'], 1, CMp, wp, D.PX))
out = {'seeds': seeds, 'block': cols, 'alarms': [{k: v for k, v in a.items() if k != 'errors'} for a in (a0, a1, a2)], 'rows': {}}
m0 = {s: metrics(D, CM, CMp, *V['coxG'][s]) for s in seeds}
for k, v in V.items():
    m = {s: metrics(D, CM, CMp, *v[s]) for s in seeds}; ci = lambda x: [round(float(q), 4) for q in np.quantile(x, [.025, .975])]
    out['rows'][k] = {'C': {q: round(float(np.mean([m[s][q] for s in seeds])), 4) for q in m[seeds[0]]},
                      'd': {q: round(float(np.mean([m[s][q] - m0[s][q] for s in seeds])), 4) for q in m[seeds[0]]},
                      'd_obs_by_seed': [round(m[s]['obs'] - m0[s]['obs'], 4) for s in seeds],
                      'obs_ci': ci(boot(v, 0, CM, W, al) - B0[0]), 'P12_ci': ci(boot(v, 1, CMp, wp, D.PX) - B0[1]),
                      'rho': round(float(np.mean([spearmanr(v[s][0], V['coxG'][s][0])[0] for s in seeds])), 3)}
    print(k, json.dumps(out['rows'][k]), flush=True)
json.dump(out, open(sys.argv[5], 'w'), indent=1)
