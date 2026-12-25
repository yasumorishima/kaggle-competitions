"""(12-26) LOGO (leave one therapy group out) paired test of own-4 replacements (files with key 0_100 from logo_patch.py)
and of extra weight-1 members (key real_100), against coxN (own-4 + 2 x TabPFN) and against a given baseline own-4 file.
usage: python3 -I val_logo_own.py <logo_dir> <data_root> <out.json> <base_own4.npz> name=file ...   (name ending in :m = member)"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import rankdata
W, ROOT, OUT, BASE = sys.argv[1:5]
b = pd.read_csv(f'{ROOT}/train.csv'); t = b['PROGRESSDAY'].values.astype(float); e = b['PROGRESS'].values.astype(int); n = len(t)
pre = (b['MENOSTAT'] == 1).values; fulv = (~pre) & (b['THERAPY1'] == 1).values; g = np.where(pre, 0, np.where(fulv, 1, 2))
def grk(v):
    o = np.empty(n)
    for k in range(3):
        m = g == k; o[m] = rankdata(v[m]) / m.sum()
    return o
TB = np.load(f'{W}/logo_tab.npz'); assert (TB['grp'] == g).all(); Gm = grk(TB['G_real'])
N = np.load(f'{W}/ref_oof.npz')['0_100'] + 2 * Gm
B = np.load(BASE)['0_100'] + 2 * Gm
BW = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=300).astype(float)
def Cw(r, m, w):
    tt, ee, rr, ww = t[m], e[m], r[m], w[m]
    M = ((ee[:, None] == 1) & ((tt[:, None] < tt[None, :]) | ((tt[:, None] == tt[None, :]) & (ee[None, :] == 0)))).astype(float)
    d = rr[:, None] - rr[None, :]; K = M * ((d > 0) + 0.5 * (d == 0)); return float(ww @ K @ ww / (ww @ M @ ww))
def pair(a, bb):
    dg = [Cw(bb, g == j, np.ones(n)) - Cw(a, g == j, np.ones(n)) for j in range(3)]
    boot = np.array([np.mean([Cw(bb, g == j, w) - Cw(a, g == j, w) for j in range(3)]) for w in BW[:200]])
    return dict(by_group=[round(x, 4) for x in dg], mean=round(float(np.mean(dg)), 4), ci=[round(float(x), 4) for x in np.quantile(boot, [.025, .975])])
res = {'base_vs_coxN': pair(N, B)}; print('base vs coxN', res['base_vs_coxN'], flush=True)
for a in sys.argv[5:]:
    nm, f = a.split('=')
    if nm.endswith(':m'):
        X = grk(np.load(f)['real_100']); res[nm] = {'coxN+': pair(N, N + X)}
    else:
        V = np.load(f)['0_100'] + 2 * Gm; res[nm] = {'vs_coxN': pair(N, V), 'vs_base': pair(B, V)}
    print(nm, res[nm], flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
