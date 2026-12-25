"""(12-26) Sanity of the yardstick: is coxG > coxN (their LB order) reproduced by obs / w_equal_thirds / strat3 / P12
(5-fold x 3 seeds, paired patient bootstrap 400) and by LOGO (3 groups, bootstrap 300)?
usage: python3 -I val_gn.py <data_root> <scratch_tasks_dir> <de500.npz> <out.json>"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
ROOT, TK, DE5, OUT = sys.argv[1:5]
b = pd.read_csv(f'{ROOT}/train.csv'); t = b['PROGRESSDAY'].values.astype(float); e = b['PROGRESS'].values.astype(int); n = len(t)
pre = (b['MENOSTAT'] == 1).values; fulv = (~pre) & (b['THERAPY1'] == 1).values; GRP = [pre, fulv, ~(pre | fulv)]
M0 = ((e[:, None] == 1) & ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0)))).astype(np.float32)
weq = np.zeros(n, np.float32)
for m in GRP: weq[m] = 1.0 / m.sum()
weq *= n / weq.sum()
Bw = np.vstack([np.ones((1, n), np.float32), np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=400).astype(np.float32)])
DES = {'obs': [(M0, Bw)], 'w_equal_thirds': [(M0, Bw * weq)], 'strat3': [(M0 * (m[:, None] & m[None, :]), Bw) for m in GRP]}
def cb(r, parts):
    dd = r[:, None] - r[None, :]; K = ((dd > 0) + 0.5 * (dd == 0)).astype(np.float32)
    return np.mean([np.einsum('bi,ij,bj->b', w, Mm * K, w) / np.einsum('bi,ij,bj->b', w, Mm, w) for Mm, w in parts], 0)
res = {}
for S0 in (100, 500):
    S = [S0, S0 + 1, S0 + 2]; folds = {s: list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)) for s in S}
    def frk(v, s):
        o = np.empty(n)
        for _, va in folds[s]: o[va] = rankdata(v[va]) / len(va)
        return o
    G = np.load(f'{TK}/nv-agent/g.npz' if S0 == 100 else f'{TK}/nv-gam/g5xx.npz')
    N = np.load(f'{TK}/nv-coxN2/ref_oof.npz' if S0 == 100 else f'{TK}/nv-coxN2/ref_oof_{S0}.npz')
    DE = np.load(f'{TK}/nv-search/oof_versions.npz' if S0 == 100 else DE5)
    for d, parts in DES.items():
        D = np.array([cb(DE[f'coxDE_real_{s}'] + 2 * frk(G[f'real_{s}'], s), parts) - cb(N[f'0_{s}'] + 2 * frk(G[f'real_{s}'], s), parts) for s in S])
        res[f'{d}_s{S0}'] = dict(d=round(float(D[:, 0].mean()), 4), by_seed=[round(float(x), 4) for x in D[:, 0]],
                                 ci=[round(float(x), 4) for x in np.quantile(D[:, 1:].mean(0), [.025, .975])])
        print(d, S0, res[f'{d}_s{S0}'], flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
