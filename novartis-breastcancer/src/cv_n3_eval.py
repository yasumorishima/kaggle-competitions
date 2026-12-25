"""(coxN3) Paired test against the full coxN2 (own 4 members + 2 x TabPFN RMST member), seeds 100-102, obs / P1 / P12.
usage: [NV_OWNQ=own_<mode>_100.npz] [NV_GQ=tab.npz] [NV_MW=2] python3 -I cv_n3_eval.py <src_dir> <data_root> <work_dir>
         <g.npz> <out.json> name=member.npz ...
Rows: +name (extra member, weight NV_MW), +all, shuffled(all) (member ranks permuted over patients), and with NV_OWNQ the
row '+Q' = own-4 OOF from cv_n3.py (+ NV_GQ instead of the coxN2 TabPFN member when given) in place of coxN2's.
Within-fold ranks, folds StratifiedKFold(5, shuffle, seed) on PROGRESS, patient bootstrap 400 (rng 1)."""
import os, sys, json, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
import nvlib_n2 as L
ROOT, WORK, GF, OUT = sys.argv[2:6]
MEM = dict(a.split('=') for a in sys.argv[6:])
SEEDS = [int(x) for x in os.environ.get('NV_SEEDS', '100,101,102').split(',')]   # 12-25: seeds/ref file selectable
base, tabs = L.load_split(ROOT, 'train'); t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int); n = len(t)
F0 = L.build_features(base, tabs)
PX = ((F0['ecog_ECOG_first'] <= 1) & (F0['THERAPY4'] == 0) & F0['ecog_n'].notna() & F0['qs_n'].notna() & F0['vs_n'].notna()).values
folds = {s: list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)) for s in SEEDS}
def frk(v, s):
    out = np.empty(n)
    for _, va in folds[s]:
        out[va] = rankdata(v[va]) / len(va)
    return out
Z = np.load(f"{WORK}/{os.environ.get('NV_REF', 'ref_n2_oof_100.npz')}"); own = {s: (Z[f'0_{s}'], Z[f'1_{s}']) for s in SEEDS}
def load(f):
    z = np.load(f); return {s: (frk(z[f'real_{s}'], s), frk(z[f'sim_{s}'], s)) for s in SEEDS}
G = load(GF); K = {k: load(f) for k, f in MEM.items()}
pm = np.random.default_rng(3).permutation(n)
import os
OWNQ = None
if os.environ.get('NV_OWNQ'):                      # own-4 OOF with group Q (cv_n3.py NV_SAVE)
    Zq = np.load(os.environ['NV_OWNQ']); OWNQ = {s: (Zq[f'0_{s}'], Zq[f'1_{s}']) for s in SEEDS}
GQ = load(os.environ['NV_GQ']) if os.environ.get('NV_GQ') else None
def combo(keys, w=float(os.environ.get('NV_MW', '2.0')), shuffle=False, o=None, g=None):
    o = o or own; g = g or G; out = {}
    for s in SEEDS:
        r = [o[s][j] + 2.0 * g[s][j] for j in (0, 1)]
        for k in keys:
            for j in (0, 1):
                v = K[k][s][j]
                r[j] = r[j] + w * (frk(v[pm], s) if shuffle else v)
        out[s] = tuple(r)
    return out
class CMat:
    def __init__(self, t, e):
        self.M = ((e[:, None] == 1) & ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0)))).astype(np.float32)
    def K(self, r):
        d = r[:, None] - r[None, :]; return self.M * ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
CM, CMp = CMat(t, e), CMat(t[PX], e[PX])
W = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=400).astype(np.float32); Wp = W[:, PX]
W = np.vstack([np.ones((1, n), np.float32), W]); Wp = np.vstack([np.ones((1, PX.sum()), np.float32), Wp])
al = np.ones(n, bool); Q = {'obs': (0, CM, W, al), 'P1': (0, CMp, Wp, PX), 'P12': (1, CMp, Wp, PX)}
def cb(v, j, C, w, ix):
    den = np.einsum('bi,ij,bj->b', w, C.M, w)
    return np.array([np.einsum('bi,ij,bj->b', w, C.K(v[s][j][ix]), w) / den for s in SEEDS])
REF = {'ref_n2(own4)': own, 'coxN2(own4+2tab)': combo([])}
B = {r: {q: cb(v, *Q[q]) for q in Q} for r, v in REF.items()}
res = {'members': MEM, 'C': {r: {q: round(float(B[r][q][:, 0].mean()), 4) for q in Q} for r in B},
       'noise_sd_coxN2': {q: round(float(B['coxN2(own4+2tab)'][q][:, 0].std(ddof=1)), 4) for q in Q}, 'rows': {}}
rows = {f'+{k}': combo([k]) for k in MEM}
if len(MEM) > 1:
    rows['+all(' + ','.join(MEM) + ')'] = combo(list(MEM))
rows['shuffled(all)'] = combo(list(MEM), shuffle=True)
if OWNQ is not None:
    rows['+Q'] = combo([], o=OWNQ, g=GQ)
    for ks in [k for k in os.environ.get('NV_QCOMBO', '').split(';') if k]:
        rows['+Q+' + ks] = combo(ks.split(','), o=OWNQ, g=GQ)
rows['coxN2 vs ref_n2'] = REF['coxN2(own4+2tab)']
for name, v in rows.items():
    row = {}
    refk = 'ref_n2(own4)' if name == 'coxN2 vs ref_n2' else 'coxN2(own4+2tab)'
    for q, args in Q.items():
        D = cb(v, *args) - B[refk][q]
        row[q] = {'d': round(float(D[:, 0].mean()), 4), 'by_seed': [round(float(x), 4) for x in D[:, 0]],
                  'ci': [round(float(x), 4) for x in np.quantile(D[:, 1:].mean(0), [.025, .975])]}
        if refk != 'ref_n2(own4)':
            D2 = cb(v, *args) - B['ref_n2(own4)'][q]; row[q]['d_vs_ref_n2'] = round(float(D2[:, 0].mean()), 4)
    row['rho'] = round(float(np.mean([spearmanr(v[s][0], REF[refk][s][0])[0] for s in SEEDS])), 3)
    res['rows'][name] = row; print(name, json.dumps(row), flush=True)
print(json.dumps({k: res[k] for k in ('C', 'noise_sd_coxN2')}))
json.dump(res, open(OUT, 'w'), indent=1)
