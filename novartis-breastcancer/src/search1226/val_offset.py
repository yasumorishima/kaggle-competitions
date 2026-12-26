"""(12-26) Paired test of an OFFSET component on top of coxN: in every validation fold (or held-out therapy group) the
patients flagged B2 (any prior regimen with PTMEDSET==3 = treated for advanced disease) get +delta on coxN's score
(own-4 within-fold rank sum + 2 x TabPFN rank), delta chosen so that coxN's implied marginal log-HR between B2 and the
rest equals the published RIBECCA landmark contrast (cohort B2 vs A, PFS KM weeks 24->72: 0.50; ClinicalTrials.gov
NCT03096847 results). Designs: obs, w_equal_thirds, strat3, P12 (as val_pair2) and LOGO (as val_logo).
Controls: the same delta given to count-matched random patients (rng 1..K).
usage: python3 val_offset.py <out.json> [mode=b2|b2pre] [K shuffles]"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
R = '/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'; TK = '/tmp/claude-0/s/189823155264/scratchpad/tasks'
OUT = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else 'b2'; K = int(sys.argv[3]) if len(sys.argv) > 3 else 5
SLOPE, TGT_B2, TGT_PRE, DFB = 0.294, 0.50, 0.03, 1.05
b = pd.read_csv(f'{R}/train.csv'); pm = pd.read_csv(f'{R}/train/PriorMED.csv')
t = b.PROGRESSDAY.values.astype(float); e = b.PROGRESS.values.astype(int); n = len(t)
B2 = b.USUBJID.isin(set(pm[pm.PTMEDSET == 3].USUBJID)).values
PRE = (b.MENOSTAT == 1).values & ~B2
pre = (b.MENOSTAT == 1).values; fulv = (~pre) & (b.THERAPY1 == 1).values; GRP = [pre, fulv, ~(pre | fulv)]
gid = np.where(pre, 0, np.where(fulv, 1, 2))
# P12 proxy rows as in val_pair2
sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src')
import nvlib_n2 as L
base, tabs = L.load_split(R, 'train'); F0 = L.build_features(base, tabs)
PX = ((F0['ecog_ECOG_first'] <= 1) & (F0['THERAPY4'] == 0) & F0['ecog_n'].notna() & F0['qs_n'].notna() & F0['vs_n'].notna()).values

def delta(S, flag, ref, tgt, fallback):
    """score shift so that SLOPE * (mean S[flag] - mean S[ref]) == tgt; >=0 for B2, any sign for PRE (bounded)."""
    if flag.sum() < 5 or ref.sum() < 5:
        d0 = fallback
    else:
        d0 = S[flag].mean() - S[ref].mean()
    return d0, tgt / SLOPE - d0

def apply(S, idx, flagB2, flagPRE):
    """S: score on rows idx (one validation unit). returns shifted score."""
    out = S.copy(); info = {}
    f = flagB2[idx]; d0, dl = delta(S, f, ~f, TGT_B2, DFB); dl = float(np.clip(dl, 0, TGT_B2 / SLOPE)); out[f] += dl; info['b2'] = (int(f.sum()), round(d0, 3), round(dl, 3))
    if MODE == 'b2pre':
        p = flagPRE[idx]; ref = ~flagB2[idx] & ~p; d0p, dlp = delta(S, p, ref, TGT_PRE, 0.56); dlp = float(np.clip(dlp, -0.5 / SLOPE, 0.5 / SLOPE)); out[p] += dlp; info['pre'] = (int(p.sum()), round(d0p, 3), round(dlp, 3))
    return out, info

def Mof(tt, ee):
    return ((ee[:, None] == 1) & ((tt[:, None] < tt[None, :]) | ((tt[:, None] == tt[None, :]) & (ee[None, :] == 0)))).astype(np.float32)
M0 = Mof(t, e); weq = np.zeros(n, np.float32)
for m in GRP: weq[m] = 1.0 / m.sum()
weq *= n / weq.sum()
# w_rib: obs reweighted to the RIBECCA cohort mix (ClinicalTrials.gov NCT03096847: A 307 / B1 26 / B2 154 of 487;
# letrozole only, so fulvestrant non-B2 rows get weight 0). A = postmenopausal non-fulvestrant non-B2, B1 = premenopausal non-B2.
wrib = np.zeros(n, np.float32); A_ = (~pre) & (~fulv) & ~B2; B1_ = pre & ~B2
for m, share in ((A_, 307 / 487), (B1_, 26 / 487), (B2, 154 / 487)): wrib[m] = share / m.sum()
wrib *= n / wrib.sum()
Bw = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=400).astype(np.float32); Bw = np.vstack([np.ones((1, n), np.float32), Bw])
Mg = [M0 * (m[:, None] & m[None, :]) for m in GRP]
DES = {'obs': (0, [(M0, Bw)]), 'w_equal_thirds': (0, [(M0, Bw * weq)]), 'strat3': (0, [(Mm, Bw) for Mm in Mg]), 'w_rib': (0, [(M0, Bw * wrib)]),
       'P12': (1, [(M0 * (PX[:, None] & PX[None, :]), Bw)])}
def cb1(r, d):
    j, parts = DES[d]; rr = r[j]; dd = rr[:, None] - rr[None, :]; Kk = ((dd > 0) + 0.5 * (dd == 0)).astype(np.float32)
    return np.mean([np.einsum('bi,ij,bj->b', w, Mm * Kk, w) / np.einsum('bi,ij,bj->b', w, Mm, w) for Mm, w in parts], 0)

res = {'mode': MODE, 'slope': SLOPE, 'target_b2': TGT_B2, 'n_B2': int(B2.sum()), 'cv': {}, 'logo': {}}
rngs = [np.random.default_rng(k + 1) for k in range(K)]
SH = [np.isin(np.arange(n), r.choice(n, B2.sum(), replace=False)) for r in rngs]          # count-matched random flags
SHP = [np.isin(np.arange(n), r.choice(n, PRE.sum(), replace=False)) & ~s for r, s in zip(rngs, SH)]
for S0 in (100, 500):
    S = [S0, S0 + 1, S0 + 2]
    Gz = np.load(f'{TK}/nv-agent/g.npz' if S0 == 100 else f'{TK}/nv-gam/g5xx.npz')
    zN = np.load(f'{TK}/nv-coxN2/ref_oof.npz' if S0 == 100 else f'{TK}/nv-coxN2/ref_oof_{S0}.npz')
    D = {d: {'real': [], **{f'shuf{k}': [] for k in range(K)}} for d in DES}; infos = []
    for s in S:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(n), e))
        ref, var = [], {'real': [], **{f'shuf{k}': [] for k in range(K)}}
        for j in (0, 1):
            g = np.empty(n)
            for _, va in folds: g[va] = rankdata(Gz[f"{'real' if j == 0 else 'sim'}_{s}"][va]) / len(va)
            Sc = zN[f'{j}_{s}'] + 2 * g; ref.append(Sc)
            for nm in var:
                fb, fp = (B2, PRE) if nm == 'real' else (SH[int(nm[4:])], SHP[int(nm[4:])])
                o = Sc.copy()
                for _, va in folds:
                    if nm == 'real':
                        o[va], inf = apply(Sc[va], va, fb, fp); infos.append(inf) if j == 0 else None
                    else:   # random rows get the delta the real flags got in the same fold
                        _, infr = apply(Sc[va], va, B2, PRE); oo = Sc[va].copy(); oo[fb[va]] += infr['b2'][2]
                        if MODE == 'b2pre': oo[fp[va]] += infr['pre'][2]
                        o[va] = oo
                var[nm].append(o)
        for d in DES:
            base_ = cb1(ref, d)
            for nm in var: D[d][nm].append(cb1(var[nm], d) - base_)
    out = {}
    for d in DES:
        out[d] = {}
        for nm, L_ in D[d].items():
            A = np.array(L_)
            out[d][nm] = {'d': round(float(A[:, 0].mean()), 4), 'by_seed': [round(float(x), 4) for x in A[:, 0]],
                          'ci': [round(float(x), 4) for x in np.quantile(A[:, 1:].mean(0), [.025, .975])]}
        print(S0, d, 'real', out[d]['real'], '| shuf d:', [out[d][f'shuf{k}']['d'] for k in range(K)], flush=True)
    res['cv'][S0] = out; res['cv'][f'{S0}_fold_info'] = infos[:15]
# LOGO: coxN = LOGO own-4 rank sum + 2 x LOGO TabPFN, ranks within the held-out group
W = f'{TK}/nv-val/logo'; TB = np.load(f'{W}/logo_tab.npz'); assert (TB['grp'] == gid).all()
def grk(v):
    o = np.empty(n)
    for k in range(3):
        m = gid == k; o[m] = rankdata(v[m]) / m.sum()
    return o
SN = np.load(f'{W}/ref_oof.npz')['0_100'] + 2 * grk(TB['G_real'])
def Cw(r, m, w):
    tt, ee, rr, ww = t[m], e[m], r[m], w[m]
    M = Mof(tt, ee).astype(float); dd = rr[:, None] - rr[None, :]; Kk = M * ((dd > 0) + 0.5 * (dd == 0)); return float(ww @ Kk @ ww / (ww @ M @ ww))
BW = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=200).astype(float)
def logo_of(fb, fp, real_info=None):
    o = SN.copy(); inf_ = []
    for k in range(3):
        idx = np.where(gid == k)[0]
        if real_info is None:
            o[idx], inf = apply(SN[idx], idx, fb, fp); inf_.append(inf)
        else:
            oo = SN[idx].copy(); oo[fb[idx]] += real_info[k]['b2'][2]
            if MODE == 'b2pre': oo[fp[idx]] += real_info[k]['pre'][2]
            o[idx] = oo
    return o, inf_
Vr, infr = logo_of(B2, PRE)
res['logo']['info'] = infr
for nm, (fb, fp) in [('real', (B2, PRE))] + [(f'shuf{k}', (SH[k], SHP[k])) for k in range(K)]:
    V = Vr if nm == 'real' else logo_of(fb, fp, infr)[0]
    dg = [Cw(V, gid == j, np.ones(n)) - Cw(SN, gid == j, np.ones(n)) for j in range(3)]
    entry = dict(by_group=[round(x, 4) for x in dg], mean=round(float(np.mean(dg)), 4))
    if nm == 'real':
        boot = np.array([np.mean([Cw(V, gid == j, w) - Cw(SN, gid == j, w) for j in range(3)]) for w in BW])
        entry['ci'] = [round(float(x), 4) for x in np.quantile(boot, [.025, .975])]
    res['logo'][nm] = entry; print('LOGO', nm, entry, flush=True)
print('LOGO info', infr)
json.dump(res, open(OUT, 'w'), indent=1)
