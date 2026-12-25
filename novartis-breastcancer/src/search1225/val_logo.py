"""(12-25 val) Leave-one-therapy-group-out validation of the 15 submitted versions (premenopausal 119 / postmenopausal
fulvestrant 228 / postmenopausal rest = AI 799): every part is refit on two groups and ranks the third (logo_patch.py,
logo_own.py, kernels/logotab for the TabPFN members). Ranks within the held-out group, own-4 rank sum + 2 x TabPFN, as in
the submitted versions. Designs: mean of the 3 group C, mean of the 2 small groups, each group alone.
Spearman with the LB order and a permutation p (20000 draws).
usage: python3 -I val_logo.py <logo_dir> <data_root> <out.json> [name=member_logo.npz ...]"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
W, ROOT, OUT = sys.argv[1:4]
b = pd.read_csv(f'{ROOT}/train.csv'); t = b['PROGRESSDAY'].values.astype(float); e = b['PROGRESS'].values.astype(int); n = len(t)
pre = (b['MENOSTAT'] == 1).values; fulv = (~pre) & (b['THERAPY1'] == 1).values; g = np.where(pre, 0, np.where(fulv, 1, 2))
def grk(v):
    o = np.empty(n)
    for k in range(3):
        m = g == k; o[m] = rankdata(v[m]) / m.sum()
    return o
O = np.load(f'{W}/logo_own.npz'); TB = np.load(f'{W}/logo_tab.npz'); assert (TB['grp'] == g).all()
own = lambda k: grk(O[f'{k}_real'])
raw = lambda k: O[f'{k}_real']                 # own-4 versions: already a within-group rank sum
Gm, Km = grk(TB['G_real']), grk(TB['K_real'])
N1 = np.load(f'{W}/ref_oof.npz')['0_100']; N2 = np.load(f'{W}/own_ref_100.npz')['0_100']; PL = grk(np.load(f'{W}/mem_PL_100.npz')['real_100'])
V = {'cox0': own('cox0'), 'coxA': own('coxA'), 'coxB': own('coxB'), 'coxC': own('coxC'), 'coxD': own('coxD'), 'coxF': own('coxF')}
DE = raw('coxDE')
V['coxG'] = DE + 2 * Gm; V['coxK'] = DE + 2 * Gm + 2 * Km; V['coxJ'] = raw('coxJown') + 2 * Gm; V['coxM'] = raw('coxMown') + 2 * Gm
V['coxS'] = V['coxM']; V['coxL'] = own('b-cox') + own('b-wb') + own('c-gb') + own('DErsf') + 2 * Gm
V['coxN'] = N1 + 2 * Gm; V['coxN2'] = N2 + 2 * Gm; V['coxPL'] = 4 * PL + 2 * Gm
LB = 'coxG coxN coxK coxL coxN2 coxJ coxF coxS cox0 coxM coxD coxC coxA coxPL coxB'.split()
def C(r, m):
    tt, ee, rr = t[m], e[m], r[m]
    M = (ee[:, None] == 1) & ((tt[:, None] < tt[None, :]) | ((tt[:, None] == tt[None, :]) & (ee[None, :] == 0)))
    d = rr[:, None] - rr[None, :]; return float((M * ((d > 0) + 0.5 * (d == 0))).sum() / M.sum())
GC = {k: [C(V[k], g == j) for j in range(3)] for k in LB}
DES = {'logo3_mean': lambda c: np.mean(c), 'logo_small2(pre,fulv)': lambda c: (c[0] + c[1]) / 2,
       'logo_pre': lambda c: c[0], 'logo_fulv': lambda c: c[1], 'logo_ai': lambda c: c[2]}
lbr = -np.arange(len(LB), dtype=float); rng = np.random.default_rng(7); perms = [rng.permutation(len(LB)) for _ in range(20000)]
res = {'group_C': {k: [round(x, 4) for x in GC[k]] for k in LB}, 'designs': {}}
for d, f in DES.items():
    x = np.array([f(GC[k]) for k in LB]); rho = spearmanr(x, lbr)[0]
    p = float((np.array([spearmanr(x, lbr[q])[0] for q in perms]) >= rho).mean())
    tab_ = [k for k in LB if k not in ('cox0', 'coxA', 'coxB', 'coxC', 'coxD', 'coxF')]
    rt = spearmanr([f(GC[k]) for k in tab_], [-LB.index(k) for k in tab_])[0]
    res['designs'][d] = dict(rho=round(float(rho), 3), p_perm=round(p, 4), rho_tabpfn9=round(float(rt), 3), scores={k: round(float(f(GC[k])), 4) for k in LB})
    print(f'{d:24s} rho={rho:+.3f} p={p:.4f} rho(TabPFN 9)={rt:+.3f}', flush=True)
for k in LB: print(k, res['group_C'][k])
json.dump(res, open(OUT, 'w'), indent=1)
# paired component tests under LOGO: coxN (and coxG) + weight-1 member, member files given as name=path (real_100 key)
EX = dict(a.split('=') for a in sys.argv[4:])
if EX:
    rb = np.random.default_rng(1); BW = rb.multinomial(n, np.full(n, 1 / n), size=300).astype(float)
    def Cw(r, m, w):
        tt, ee, rr, ww = t[m], e[m], r[m], w[m]
        M = ((ee[:, None] == 1) & ((tt[:, None] < tt[None, :]) | ((tt[:, None] == tt[None, :]) & (ee[None, :] == 0)))).astype(float)
        d = rr[:, None] - rr[None, :]; K = M * ((d > 0) + 0.5 * (d == 0)); return float(ww @ K @ ww / (ww @ M @ ww))
    res['components'] = {}
    for nm, f in EX.items():
        X = grk(np.load(f)['real_100'])
        for refn in ('coxN', 'coxG'):
            a, bb = V[refn], V[refn] + X
            dg = [Cw(bb, g == j, np.ones(n)) - Cw(a, g == j, np.ones(n)) for j in range(3)]
            boot = np.array([np.mean([Cw(bb, g == j, w) - Cw(a, g == j, w) for j in range(3)]) for w in BW[:150]])
            res['components'][f'{refn}+{nm}'] = dict(by_group=[round(x, 4) for x in dg], mean=round(float(np.mean(dg)), 4),
                                                    ci=[round(float(x), 4) for x in np.quantile(boot, [.025, .975])])
            print(refn, '+', nm, res['components'][f'{refn}+{nm}'], flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
