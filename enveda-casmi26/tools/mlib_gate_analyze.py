# ours (12-07): analysis of mlib_gate_sim.py output. Per (query, condition): structure-level library-match evidence,
# weak-group emulation (entropy library_max calibrated on the e3v validation molecules' real library_max), false / true
# promotion rates by gate variable, a pre-declared gate family chosen on the search half (by structure), confirm-half
# numbers with bootstrap intervals, and the conversion to expected public-LB molecules. No data is written to the repo.
# usage: python3 -I mlib_gate_analyze.py RES.pkl VAL_EVIDENCE.parquet VAL_RANKS.csv [METRIC_KEYS.pkl]
import sys, pickle, hashlib, itertools, json
from collections import defaultdict
import numpy as np, pandas as pd

RES, EV, VR = sys.argv[1:4]
KEY = pickle.load(open(sys.argv[4], 'rb')) if len(sys.argv) > 4 else {}   # ik14 -> metric identity (tautomer-canonical)
res = pickle.load(open(RES, 'rb'))
ev = pd.read_parquet(EV)
real_lm = ev.groupby('molecule_id').library_max.max().to_dict()
leader = ev[ev.baseline_rank == 1].set_index('molecule_id').metric_key.to_dict()
vr = pd.read_csv(VR).set_index('molecule_id').val_armB_fwfc.to_dict()      # truth rank in the final arm (0 = absent)
MT = 0.30   # agreement threshold for counting library spectra


def evidence(r, cond):
    rows = [p for p in r['pairs'] if not (cond == 'abs' and p[1] == r['true'])]
    if not rows:
        return None
    best = {}                              # ik -> pair with max score
    rowbest = defaultdict(float)           # (ik,row) -> max score over query spectra
    qbest = {}                             # query spectrum -> (score, ik)
    lm0 = lm1 = 0.0
    lmik = defaultdict(float)
    for j, ik, x, inst, s, f, n, m, e0, e1 in rows:
        if ik not in best or s > best[ik][4]:
            best[ik] = (j, ik, x, inst, s, f, n, m)
        rowbest[(ik, x)] = max(rowbest[(ik, x)], s)
        if j not in qbest or s > qbest[j][0]:
            qbest[j] = (s, ik)
        lm0, lm1 = max(lm0, e0), max(lm1, e1)
        lmik[ik] = max(lmik[ik], e0)
    order = sorted(best.values(), key=lambda t: -t[4])
    top = order[0]
    ik1, s1 = top[1], top[4]
    s2 = order[1][4] if len(order) > 1 else 0.0
    k = sum(1 for (ik, x), s in rowbest.items() if ik == ik1 and s >= MT)
    qa = [ik for s, ik in qbest.values() if s > 0]
    qagree = (sum(1 for ik in qa if ik == ik1) / len(qa)) if qa else 0.0
    st = best[r['true']][4] if r['true'] in best else 0.0
    lm_top = max(lmik.items(), key=lambda kv: kv[1])[0] if lmik else None
    return dict(qid=r['qid'], set=r['set'], cond=cond, true=r['true'], ik1=ik1, s1=s1, s2=s2, d2=s1 - s2, f=top[5], n=top[6],
                m=top[7], inst=top[3], k=k, qagree=qagree, nspec=r['nspec'], mh=('[M+H]+' in r['adducts']),
                lm0=lm0, lm1=lm1, s_true=st, hit=(ik1 == r['true']), lmtop_true=(lm_top == r['true']), ncand=len(best))


R = []
for r in res:
    for c in r['conds']:
        e = evidence(r, c)
        if e is None:
            e = dict(qid=r['qid'], set=r['set'], cond=c, true=r['true'], ik1=None, s1=0.0, s2=0.0, d2=0.0, f=0.0, n=0.0, m=0, inst='',
                     k=0, qagree=0.0, nspec=r['nspec'], mh=('[M+H]+' in r['adducts']), lm0=0.0, lm1=0.0, s_true=0.0, hit=False,
                     lmtop_true=False, ncand=0)
        R.append(e)
D = pd.DataFrame(R)
D['hit'] = [(a is not None) and KEY.get(a, a) == KEY.get(t, t) for a, t in zip(D.ik1, D.true)]
n_t = int(((D.cond == 'abs') & D.hit).sum())
D = D[~((D.cond == 'abs') & D.hit)].reset_index(drop=True)   # absent rows whose top structure IS the truth under the metric
D['half'] = D.true.map(lambda k: int(hashlib.md5(k.encode()).hexdigest(), 16) % 2)     # 0 = search, 1 = confirm
# E: real leader score and truth rank
lead_s = {}
for r in res:
    if r['set'] != 'E':
        continue
    L = leader.get(r['qid'])
    sc = defaultdict(float)
    for j, ik, x, inst, s, *_ in r['pairs']:
        sc[ik] = max(sc[ik], s)
    lead_s[r['qid']] = sc.get(L, 0.0)
D['s_lead_real'] = D.qid.map(lead_s)
D['rank_real'] = D.qid.map(vr)
D['lm_real'] = D.qid.map(real_lm)

out = []
P = lambda *a: out.append(' '.join(str(x) for x in a))

# ---- 1. weak-group emulation, calibrated on E (structure absent, real engine library_max known) ----
E = D[(D.set == 'E') & D.lm_real.notna()]
P('## weak emulation on E (n=%d, structure absent, real library_max from the e3v frozen evidence)' % len(E))
for v in ('lm0', 'lm1'):
    P(v, 'spearman vs real', round(E[[v, 'lm_real']].corr('spearman').iloc[0, 1], 3), 'pearson', round(E[[v, 'lm_real']].corr().iloc[0, 1], 3),
      'median', round(E[v].median(), 3), 'real median', round(E.lm_real.median(), 3))
real_weak = E.lm_real < 0.825
best = None
for v in ('lm0', 'lm1'):
    for t in np.arange(0.60, 0.99, 0.025):
        a = ((E[v] < t) == real_weak).mean()
        if best is None or a > best[0]:
            best = (a, v, round(float(t), 3))
P('real weak share on E', round(real_weak.mean(), 3), '| best emulation', best[1], '<', best[2], 'agreement', round(best[0], 3))
VAR, THR = best[1], best[2]
# robustness: emulated threshold that reproduces the real weak share
t_share = float(np.quantile(E[VAR], real_weak.mean()))
P('threshold reproducing the real weak share:', round(t_share, 3))
D['weak'] = D[VAR] < THR
D.loc[D.lm_real.notna(), 'weak'] = D.lm_real < 0.825          # E: use the real value
D['weak'] = D.weak.astype(bool)
P('weak share by set/cond:', D.groupby(['set', 'cond']).weak.mean().round(3).to_dict())
pre = D[D.cond == 'pre']
P('present molecules: true structure has a scored library spectrum (same adduct, >=4 matched) =',
  round((pre.s_true > 0).mean(), 3), '| weak share among present =', round(pre.weak.mean(), 3))

# P(current rank 1 correct | weak, absent) from E's real ranks
Ew = D[(D.set == 'E') & D.weak]
p1_abs = float((Ew.rank_real == 1).mean())
loss_abs_E = Ew.rank_real.map(lambda r: (1.0 / r - 1.0 / (r + 1)) if r and r > 0 else 0.0)
P('E weak: n', len(Ew), 'P(rank1 correct)', round(p1_abs, 3), 'mean loss per promotion', round(loss_abs_E.mean(), 3))
L_ABS = float(loss_abs_E.mean())
D['loss_if_promoted'] = L_ABS
D.loc[D.set == 'E', 'loss_if_promoted'] = D.loc[D.set == 'E', 'rank_real'].map(
    lambda r: (1.0 / r - 1.0 / (r + 1)) if r and r > 0 else 0.0)
# present: P(rank 1 already correct) proxy = the true structure has the top entropy library score among candidates
prew = D[(D.cond == 'pre') & D.weak]
P1_PRE = float(prew.lmtop_true.mean())
P('present weak: n', len(prew), 'proxy P(rank1 correct) = true structure tops the entropy library channel:', round(P1_PRE, 3))


def gate_mask(df, g, margin=True):
    s, m, d2, k, nl = g
    ok = (df.s1 >= s) & (df.m >= m) & (df.d2 >= d2) & (df.k >= k) & (df.n >= nl) & df.ik1.notna()
    if margin:
        lead = np.where(df.cond == 'pre', 0.0, 0.0)
        if 'E' in set(df.set):
            lead = np.where(df.set == 'E', df.s_lead_real.fillna(0.0), lead)
        ok &= (df.s1 - lead) >= 0.10
    return ok


def delta(df, g, p1=None):
    """Per-row expected RR change of the gate (weak rows only; non-weak rows contribute 0)."""
    p1 = P1_PRE if p1 is None else p1
    ok = (gate_mask(df, g) & df.weak).astype(float)
    d = np.zeros(len(df))
    a = (df.cond == 'abs').values
    d[a] = -ok.values[a] * df.loss_if_promoted.values[a]
    pr = ~a
    hit = df.hit.values
    wrong_vs_true = (df.s1 - df.s_true).values >= 0.10   # a wrong promotion must beat the true leader's own score by 0.10
    d[pr] = ok.values[pr] * np.where(hit[pr].astype(bool), (1 - p1) * 1.0, -p1 * 0.5 * wrong_vs_true[pr])
    return d


# ---- 2. rate tables ----
def rates(df, g):
    w = df[df.weak]
    ok = gate_mask(w, g)
    ab = w.cond == 'abs'
    pr = ~ab
    return dict(false_abs=round(float(ok[ab].mean()), 3) if ab.any() else None,
                true_pre=round(float((ok & w.hit)[pr].mean()), 3) if pr.any() else None,
                wrong_pre=round(float((ok & ~w.hit)[pr].mean()), 3) if pr.any() else None)


BASE = (0.30, 4, 0.0, 1, 0.0)
P('\n## rates on weak rows, one variable at a time (others at the public gate: score>=0.30, matched>=4, leader margin 0.10)')
P('cells: false = promoted share on structure-absent weak rows; true / wrong = share of present weak rows promoting the true / another structure')
for name, idx, vals in (('score', 0, [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]), ('matched', 1, [4, 6, 8, 10, 12]),
                        ('runner-up margin', 2, [0.0, 0.05, 0.10, 0.20, 0.30]), ('agreeing lib spectra', 3, [1, 2, 3, 4]),
                        ('nl cos', 4, [0.0, 0.2, 0.3, 0.4, 0.5])):
    for v in vals:
        g = list(BASE); g[idx] = v; g = tuple(g)
        row = {s: rates(D[D.set.isin(S)], g) for s, S in (('E', ['E']), ('E2', ['E2']), ('NPabs', ['NP']), ('Oabs', ['O']))}
        P(f'{name:>22} >= {v:<5}', 'false E %s E2 %s NP %s O %s' % (row['E']['false_abs'], rates(D[D.set == 'E2'], g)['false_abs'],
          rates(D[(D.set == 'NP') & (D.cond == 'abs')], g)['false_abs'], rates(D[(D.set == 'O') & (D.cond == 'abs')], g)['false_abs']),
          '| present NP true %s wrong %s | O true %s wrong %s' % (
              rates(D[(D.set == 'NP') & (D.cond == 'pre')], g)['true_pre'], rates(D[(D.set == 'NP') & (D.cond == 'pre')], g)['wrong_pre'],
              rates(D[(D.set == 'O') & (D.cond == 'pre')], g)['true_pre'], rates(D[(D.set == 'O') & (D.cond == 'pre')], g)['wrong_pre']))
# frag cos separately, and descriptive cuts
P('\nfrag cos >= t (others public):')
for t in (0.0, 0.3, 0.5, 0.7):
    sub = D[D.f >= t]
    P(f'  f>={t}', rates(sub, BASE), 'n_weak_rows', int(sub.weak.sum()))
P('query spectra agreeing (all query spectra with a score pick ik1):')
for t in (0.0, 0.5, 1.0):
    sub = D[D.qagree >= t]
    P(f'  qagree>={t}', rates(sub, BASE))
P('query has [M+H]+ / not:', rates(D[D.mh], BASE), rates(D[~D.mh], BASE))
P('top library spectrum instrument (weak promoted rows, abs):',
  D[D.weak & (D.cond == 'abs') & gate_mask(D, BASE)].inst.value_counts().head(8).to_dict())
P('top library spectrum instrument (weak promoted rows, pre & hit):',
  D[D.weak & (D.cond == 'pre') & gate_mask(D, BASE) & D.hit].inst.value_counts().head(8).to_dict())
P('margin-over-leader check on E (public gate with vs without the real leader score):',
  round(float((gate_mask(D[D.set == 'E'], BASE) & D[D.set == 'E'].weak).mean()), 3),
  round(float((gate_mask(D[D.set == 'E'], BASE, margin=False) & D[D.set == 'E'].weak).mean()), 3))

# ---- 3. gate family, search / confirm ----
FAM = list(itertools.product([0.30, 0.40, 0.50, 0.60, 0.70], [4, 6, 8], [0.0, 0.10, 0.20], [1, 2], [0.0, 0.3]))
P('\n## gate family: %d gates (score x matched x runner-up margin x agreeing spectra x nl cos), leader margin 0.10 always' % len(FAM))
NWEAK = 88


def net(df, g, pi, p1=None):
    d = delta(df, g, p1)
    w = df.weak.values
    a = (df.cond == 'abs').values & w
    pr = (df.cond == 'pre').values & w
    ea = d[a].mean() if a.any() else 0.0
    ep = d[pr].mean() if pr.any() else 0.0
    return NWEAK * (pi * ep + (1 - pi) * ea), ea, ep


# share of weak molecules whose true structure is in the library
f_weak = float(D[D.cond == 'pre'].weak.mean())
PI_LO = min(1.0, 0.16 * f_weak / (88 / 130))
PI_HI = min(1.0, 0.30 * f_weak / (88 / 130))
P('pi (share of weak with the true structure in the library): low %.3f (class 1 = 16%% of molecules, author estimate) / high %.3f (class 1 = 30%%);'
  ' f = weak share among present molecules = %.3f, weak = 88/130' % (PI_LO, PI_HI, f_weak))
S0 = D[D.half == 0]
S1 = D[D.half == 1]
scores = sorted(((net(S0, g, PI_LO)[0], g) for g in FAM), key=lambda t: (-t[0], -t[1][0]))
P('search half: top 8 gates by net molecules (low pi):')
for v, g in scores[:8]:
    P('  ', g, round(v, 3), 'high-pi', round(net(S0, g, PI_HI)[0], 3))
P('search half: public gate', BASE, round(net(S0, BASE, PI_LO)[0], 3), 'high', round(net(S0, BASE, PI_HI)[0], 3))
GSEL = scores[0][1]
P('chosen gate:', GSEL)

# ---- confirm half with bootstrap (molecules resampled within present / absent groups) ----
rng = np.random.default_rng(0)


def boot(df, g, pi, B=2000, p1=None):
    d = delta(df, g, p1)
    w = df.weak.values
    a = d[(df.cond == 'abs').values & w]
    p = d[(df.cond == 'pre').values & w]
    est = NWEAK * (pi * (p.mean() if len(p) else 0) + (1 - pi) * (a.mean() if len(a) else 0))
    bs = []
    for _ in range(B):
        aa = a[rng.integers(0, len(a), len(a))] if len(a) else np.zeros(1)
        pp = p[rng.integers(0, len(p), len(p))] if len(p) else np.zeros(1)
        bs.append(NWEAK * (pi * pp.mean() + (1 - pi) * aa.mean()))
    return round(est, 3), [round(float(x), 3) for x in np.quantile(bs, [0.025, 0.975])], len(a), len(p)


P('\n## confirm half (n weak abs rows / weak present rows given)')
for nm, g in (('chosen', GSEL), ('public', BASE)):
    for pin, pi in (('low', PI_LO), ('high', PI_HI)):
        P(f'{nm} {g} pi-{pin}:', boot(S1, g, pi), '| rates', rates(S1, g))
P('do-nothing baseline: 0 molecules (no list changes)')
P('sensitivity of the chosen gate to P(rank1 already correct | present, weak) in {0.2, 0.5, 0.8} (low pi, confirm):',
  [boot(S1, GSEL, PI_LO, B=500, p1=x)[0] for x in (0.2, 0.5, 0.8)])
P('per-set confirm rates of the chosen gate:', {s: rates(S1[S1.set == s], GSEL) for s in ('E', 'E2', 'NP', 'O')})
P('counts confirm weak: abs', int(((S1.cond == 'abs') & S1.weak).sum()), 'pre', int(((S1.cond == 'pre') & S1.weak).sum()),
  '| promotions abs', int((gate_mask(S1, GSEL) & S1.weak & (S1.cond == 'abs')).sum()),
  'pre true', int((gate_mask(S1, GSEL) & S1.weak & (S1.cond == 'pre') & S1.hit).sum()),
  'pre wrong', int((gate_mask(S1, GSEL) & S1.weak & (S1.cond == 'pre') & ~S1.hit).sum()))
for x in (0.2, 0.5, 0.65, 0.8):
    P('chosen gate, P(rank1 correct | present weak) =', x, 'confirm low pi', boot(S1, GSEL, PI_LO, p1=x), 'high pi', boot(S1, GSEL, PI_HI, p1=x))
P('absent rows dropped because the top library structure equals the truth under the metric (tautomer):', n_t)
print('\n'.join(out))
