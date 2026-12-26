"""(12-26 nv1226b: swap rows) (12-26 copy of val_pair.py: with NV_DE500=<npz of coxDE own-4 at seeds 500-502> the coxG row is also made at seed 500.)
(12-25 val) Paired test of one extra member against coxG and coxN (5-fold x seeds 100-102, within-fold ranks), on the
designs of val_designs.py: obs, w_equal_thirds (therapy groups weighted to 1/3 each, like MONALEESA-2/-3/-7),
strat3 (mean within-group C), P12. Patient bootstrap 400 (same draws for every row); shuffled control = member ranks
permuted over patients.
usage: [NV_OWNREP=own_a.npz,own_b.npz] python3 -I val_pair.py <src_dir> <data_root> <scratch_tasks_dir> <member.npz> <weight> <out.json>"""
import sys, json, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
import nvlib_n2 as L
ROOT, TK, MF, WT, OUT = sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6]
import os
S0 = int(os.environ.get('NV_S0', '100')); S = [S0, S0 + 1, S0 + 2]      # 500: replication against coxN only
base, tabs = L.load_split(ROOT, 'train'); t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int); n = len(t)
F0 = L.build_features(base, tabs)
PX = ((F0['ecog_ECOG_first'] <= 1) & (F0['THERAPY4'] == 0) & F0['ecog_n'].notna() & F0['qs_n'].notna() & F0['vs_n'].notna()).values
pre = (base['MENOSTAT'] == 1).values; fulv = (~pre) & (base['THERAPY1'] == 1).values; GRP = [pre, fulv, ~(pre | fulv)]
folds = {s: list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)) for s in S}
def frk(v, s):
    o = np.empty(n)
    for _, va in folds[s]: o[va] = rankdata(v[va]) / len(va)
    return o
def ld(f, p='', raw=False):
    z = np.load(f); g = (lambda v, s: v) if raw else frk          # raw: already a within-fold rank sum (autocv, 4 members)
    return {s: (g(z[f'{p}real_{s}'], s), g(z[f'{p}sim_{s}'], s)) for s in S}
G = ld(f'{TK}/nv-agent/g.npz' if S0 == 100 else f'{TK}/nv-gam/g5xx.npz')
zN = np.load(f'{TK}/nv-coxN2/ref_oof.npz' if S0 == 100 else f'{TK}/nv-coxN2/ref_oof_{S0}.npz'); N1 = {s: (zN[f'0_{s}'], zN[f'1_{s}']) for s in S}
X = ld(MF); pm = np.random.default_rng(3).permutation(n)
Xs = {s: (frk(X[s][0][pm], s), frk(X[s][1][pm], s)) for s in S}
add = lambda *ps: {s: tuple(sum(w * p[s][j] for w, p in ps) for j in (0, 1)) for s in S}
REF = {'coxN': add((1, N1), (2, G))}
if S0 == 100:
    DE = ld(f'{TK}/nv-search/oof_versions.npz', 'coxDE_', raw=True); REF = {'coxG': add((1, DE), (2, G)), **REF}
elif os.environ.get('NV_DE500'):
    DE = ld(os.environ['NV_DE500'], 'coxDE_', raw=True); REF = {'coxG': add((1, DE), (2, G)), **REF}
ROWS = {}
import os
OWNREP = [x for x in os.environ.get('NV_OWNREP', '').split(',') if x]     # own-4 replacements (0_s/1_s files): + 2 x TabPFN
def ldown(f):
    z = np.load(f); return {s: (z[f'0_{s}'], z[f'1_{s}']) for s in S}
for r, v in REF.items():
    ROWS[r] = {'+member': add((1, v), (WT, X))}
    if r == 'coxN':
        ROWS[r]['swap: own4+2*member (no TabPFN)'] = add((1, N1), (2, X))
        ROWS[r]['own4+1*TabPFN+1*member'] = add((1, N1), (1, G), (1, X))
    for f in OWNREP:
        ROWS[r]['own->' + os.path.basename(f)] = add((1, ldown(f)), (2, G))
def Mof(tt, ee):
    return ((ee[:, None] == 1) & ((tt[:, None] < tt[None, :]) | ((tt[:, None] == tt[None, :]) & (ee[None, :] == 0)))).astype(np.float32)
M0 = Mof(t, e); weq = np.zeros(n, np.float32)
for m in GRP: weq[m] = 1.0 / m.sum()
weq *= n / weq.sum()
Bw = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=400).astype(np.float32)
Bw = np.vstack([np.ones((1, n), np.float32), Bw])
Mg = [M0 * (m[:, None] & m[None, :]) for m in GRP]
DES = {'obs': (0, [(M0, Bw)]), 'w_equal_thirds': (0, [(M0, Bw * weq)]), 'strat3': (0, [(Mm, Bw) for Mm in Mg]),
       'P12': (1, [(M0 * (PX[:, None] & PX[None, :]), Bw)])}
def cb(v, d):
    j, parts = DES[d]; out = []
    for s in S:
        r = v[s][j]; dd = r[:, None] - r[None, :]; K = ((dd > 0) + 0.5 * (dd == 0)).astype(np.float32)
        out.append(np.mean([np.einsum('bi,ij,bj->b', w, Mm * K, w) / np.einsum('bi,ij,bj->b', w, Mm, w) for Mm, w in parts], 0))
    return np.array(out)                                   # seeds x (1 + boot)
res = {'member': MF, 'weight': WT, 'rows': {}}
for r, v in REF.items():
    base_ = {d: cb(v, d) for d in DES}
    res['rows'][r] = {'C': {d: round(float(base_[d][:, 0].mean()), 4) for d in DES}}
    for nm, vv in ROWS[r].items():
        row = {}
        for d in DES:
            D = cb(vv, d) - base_[d]
            row[d] = {'d': round(float(D[:, 0].mean()), 4), 'by_seed': [round(float(x), 4) for x in D[:, 0]],
                      'ci': [round(float(x), 4) for x in np.quantile(D[:, 1:].mean(0), [.025, .975])]}
        row['rho'] = round(float(np.mean([spearmanr(vv[s][0], v[s][0])[0] for s in S])), 3)
        res['rows'][r][nm] = row; print(r, nm, json.dumps(row), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
