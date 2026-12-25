"""(12-25 val) Which local validation design predicts the public-LB order of our 15 submissions?
Every version's OOF is rebuilt (5-fold x seeds 100-102, StratifiedKFold on PROGRESS, within-fold ranks; own-4 rank sum
+ 2 x TabPFN RMST member, as in cv_n3_eval). Each design gives a score per version (mean over seeds); the score is
compared with the LB order (sortBy=publicScore) by Spearman, permutation p (LB labels permuted, 20000 draws).
usage: python3 -I val_designs.py <src_dir> <data_root> <scratch_tasks_dir> <out.json>"""
import os, sys, json, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
import nvlib_n2 as L
ROOT, TK, OUT = sys.argv[2:5]; S = [100, 101, 102]
base, tabs = L.load_split(ROOT, 'train'); t = base['PROGRESSDAY'].values.astype(float); e = base['PROGRESS'].values.astype(int); n = len(t)
F0 = L.build_features(base, tabs)
PX = ((F0['ecog_ECOG_first'] <= 1) & (F0['THERAPY4'] == 0) & F0['ecog_n'].notna() & F0['qs_n'].notna() & F0['vs_n'].notna()).values
pre = (base['MENOSTAT'] == 1).values; fulv = (~pre) & (base['THERAPY1'] == 1).values; ai = ~(pre | fulv)
GRP = {'pre': pre, 'fulv': fulv, 'ai': ai}
folds = {s: list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e)) for s in S}
def frk(v, s):
    o = np.empty(n)
    for _, va in folds[s]: o[va] = rankdata(v[va]) / len(va)
    return o
def ld(f, pre_='', raw=False):
    z = np.load(f); g = (lambda v, s: v) if raw else frk          # raw: already a within-fold rank sum (autocv, 4 members)
    return {s: (g(z[f'{pre_}real_{s}'], s), g(z[f'{pre_}sim_{s}'], s)) for s in S}
def ldown(f):
    z = np.load(f); return {s: (z[f'0_{s}'], z[f'1_{s}']) for s in S}
def add(*parts):
    return {s: tuple(sum(w * p[s][j] for w, p in parts) for j in (0, 1)) for s in S}
G = ld(f'{TK}/nv-agent/g.npz'); K12 = ld(f'{TK}/nv-agent/tabk365.npz'); PL = ld(f'{TK}/nv-gam/mem_PL_100.npz')
OV = f'{TK}/nv-search/oof_versions.npz'; AS = f'{TK}/nv-val/asm.npz'; LV = f'{TK}/nv-agent/liver2_100.npz'
V = {k: ld(OV, k + '_') for k in ('cox0', 'coxC', 'coxD', 'coxF')}
V.update({k: ld(AS, k + '_') for k in ('coxA', 'coxB')})
DE = ld(OV, 'coxDE_', raw=True)
V['coxG'] = add((1, DE), (2, G)); V['coxK'] = add((1, DE), (2, G), (2, K12))
V['coxJ'] = add((1, ld(AS, 'coxJown_', raw=True)), (2, G)); V['coxM'] = add((1, ld(AS, 'coxMown_', raw=True)), (2, G)); V['coxS'] = V['coxM']
V['coxL'] = add((1, ld(LV, 'b-cox_')), (1, ld(LV, 'b-wb_')), (1, ld(LV, 'c-gb_')), (1, ld(AS, 'DErsf_')), (2, G))
V['coxN'] = add((1, ldown(f'{TK}/nv-coxN2/ref_oof.npz')), (2, G)); V['coxN2'] = add((1, ldown(f'{TK}/nv-coxN3/ref_n2_oof_100.npz')), (2, G))
V['coxPL'] = add((4, PL), (2, G))
LB = 'coxG coxN coxK coxL coxN2 coxJ coxF coxS cox0 coxM coxD coxC coxA coxPL coxB'.split()
def M(tt, ee):
    return ((ee[:, None] == 1) & ((tt[:, None] < tt[None, :]) | ((tt[:, None] == tt[None, :]) & (ee[None, :] == 0)))).astype(np.float32)
M0 = M(t, e)
def C(r, Mm, w=None, ix=None):
    if ix is not None: r = r[ix]
    d = r[:, None] - r[None, :]; K = Mm * ((d > 0) + 0.5 * (d == 0))
    if w is None: return float(K.sum() / Mm.sum())
    return float(w @ K @ w / (w @ Mm @ w))
# designs (fixed before looking at the correlations; all on the same OOF)
MP = M(t[PX], e[PX]); MG = {g: M(t[m], e[m]) for g, m in GRP.items()}
Mt730 = M0 * (t[:, None] <= 730); Mt365 = M0 * (t[:, None] <= 365)
weq = np.zeros(n, np.float32)
for g, m in GRP.items(): weq[m] = 1.0 / m.sum()                       # equal thirds (MONALEESA-2/-3/-7 are ~1/3 each)
weq *= n / weq.sum()
DES = {
 'obs': lambda v: C(v[0], M0),
 'P1': lambda v: C(v[0], MP, ix=PX),
 'P12': lambda v: C(v[1], MP, ix=PX),
 'proxy(0.5obs+0.5P12)': lambda v: 0.5 * C(v[0], M0) + 0.5 * C(v[1], MP, ix=PX),
 'strat3(mean within-group C)': lambda v: np.mean([C(v[0], MG[g], ix=m) for g, m in GRP.items()]),
 'trunc730': lambda v: C(v[0], Mt730),
 'trunc365': lambda v: C(v[0], Mt365),
 'w_equal_thirds': lambda v: C(v[0], M0, w=weq),
 'w_equal_thirds_P1': lambda v: C(v[0], MP, w=weq[PX], ix=PX),
}
sc = {d: {k: float(np.mean([f(V[k][s]) for s in S])) for k in LB} for d, f in DES.items()}
lbr = -np.arange(len(LB), dtype=float)
rng = np.random.default_rng(7); perms = [rng.permutation(len(LB)) for _ in range(20000)]
res = {'n_designs': len(DES), 'lb_order': LB, 'designs': {}}
for d in DES:
    x = np.array([sc[d][k] for k in LB]); rho = spearmanr(x, lbr)[0]
    null = np.array([spearmanr(x, lbr[p])[0] for p in perms]); p = float((null >= rho).mean())
    tab_ = [k for k in LB if k not in ('cox0', 'coxA', 'coxB', 'coxC', 'coxD', 'coxF')]
    rt = spearmanr([sc[d][k] for k in tab_], [-LB.index(k) for k in tab_])[0]
    res['designs'][d] = dict(rho=round(float(rho), 3), p_perm=round(p, 4), rho_tabpfn9=round(float(rt), 3),
                             scores={k: round(sc[d][k], 4) for k in LB})
    print(f'{d:30s} rho={rho:+.3f} p={p:.4f} rho(TabPFN 9)={rt:+.3f}', flush=True)
# noise ceiling: how well does the full-data obs order predict the order on a random 201-patient public-like half?
full = np.array([sc['obs'][k] for k in LB]); ce = []; ce9 = []
T9 = [i for i, k in enumerate(LB) if k not in ('cox0', 'coxA', 'coxB', 'coxC', 'coxD', 'coxF')]
r2 = np.random.default_rng(11)
for b in range(200):
    ix = np.sort(r2.choice(n, 201, replace=False)); Mb = M(t[ix], e[ix])
    sub = np.array([np.mean([C(V[k][s][0], Mb, ix=ix) for s in S]) for k in LB])
    ce.append(spearmanr(full, sub)[0]); ce9.append(spearmanr(full[T9], sub[T9])[0])
res['ceiling_obs201'] = dict(mean=round(float(np.mean(ce)), 3), q10=round(float(np.quantile(ce, .1)), 3), q90=round(float(np.quantile(ce, .9)), 3))
res['ceiling_obs201_tabpfn9'] = dict(mean=round(float(np.mean(ce9)), 3), q10=round(float(np.quantile(ce9, .1)), 3), q90=round(float(np.quantile(ce9, .9)), 3))
print('ceiling (full obs order vs 201-patient subsample order):', res['ceiling_obs201'], 'TabPFN 9:', res['ceiling_obs201_tabpfn9'])
json.dump(res, open(OUT, 'w'), indent=1)
