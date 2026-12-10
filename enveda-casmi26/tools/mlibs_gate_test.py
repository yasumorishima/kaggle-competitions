# ours (12-07): unit test of kernels/e3/ours_mlibs.py's gate against the measurement (mlib_gate_sim.py output) on the
# confirm half: the same queries and per-condition libraries are rebuilt with the simulation's own code, then
# mlibs_decide() must gate in exactly the rows the analysis gate (score >= 0.7, matched >= 6, runner-up margin >= 0.2,
# agreeing library spectra >= 2, margin over the leader >= 0.10) gates in, with the same top structure.
# usage: python3 -I mlibs_gate_test.py TRAIN.parquet TRAIN_META.parquet E180NIT.parquet VAL_TRUTH.csv RES.pkl VAL_EVIDENCE.parquet
import sys, os, pickle, hashlib
from collections import defaultdict
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN, META, NIT, VT, RES, EV = sys.argv[1:7]
# 1. the simulation's own query construction (code up to its library step), run in this namespace
src = open(os.path.join(HERE, 'mlib_gate_sim.py'), encoding='utf-8').read()
src = src.split('# ---------------- library rows per query ----------------')[0]
sys.argv = ['x', TRAIN, META, NIT, VT, '/dev/null', '300', '400']
ns = {'__name__': 'sim'}
exec(compile(src, 'mlib_gate_sim_head', 'exec'), ns)
queries, meta = ns['queries'], ns['meta']
# 2. the kernel cell's functions (everything before its call block)
cell = open(os.path.join(HERE, '..', 'kernels', 'e3', 'ours_mlibs.py'), encoding='utf-8').read().split('# ==== call ====')[0]
K = {}
exec(compile(cell, 'ours_mlibs', 'exec'), K)
G = K['MLIBS_GATE']
half = lambda k: int(hashlib.md5(k.encode()).hexdigest(), 16) % 2
queries = [q for q in queries if half(q['true']) == 1]
ev = pd.read_parquet(EV)
leader = ev[ev.baseline_rank == 1].set_index('molecule_id').metric_key.to_dict()
res = {r['qid']: r for r in pickle.load(open(RES, 'rb'))}


def sim_gate(r, cond, lead):
    rows = [p for p in r['pairs'] if not (cond == 'abs' and p[1] == r['true'])]
    best, rowbest = {}, defaultdict(float)
    for j, ik, x, inst, s, f, n, m, e0, e1 in rows:
        if ik not in best or s > best[ik][0]:
            best[ik] = (s, m)
        rowbest[(ik, x)] = max(rowbest[(ik, x)], s)
    if not best:
        return None
    o = sorted(best.items(), key=lambda kv: -kv[1][0])
    ik1, (s1, m1) = o[0]
    s2 = o[1][1][0] if len(o) > 1 else 0.0
    k = sum(1 for (ik, x), s in rowbest.items() if ik == ik1 and s >= G['agree_tau'])
    sl = best[lead][0] if lead in best else 0.0
    ok = s1 >= G['score'] and m1 >= G['matched'] and s1 - s2 >= G['runner_up'] and k >= G['agree'] and s1 - sl >= G['leader']
    return ik1 if ok else None


# 3. libraries per query and condition, scored by the kernel cell's code
SH = K['_MLIBS_SH']
lm = meta[meta.adduct.isin(SH) & meta.mass.notna()]
ms = lm.sort_values('mass')
mv = ms.mass.values
need, plan = set(), []
for q in queries:
    m = float(np.median([p - SH[a] for _, _, p, a in q['spectra']]))
    lo, hi = np.searchsorted(mv, [m * (1 - 1e-5), m * (1 + 1e-5)])
    part = ms.iloc[lo:hi]
    part = part[part.adduct.isin({a for *_, a in q['spectra']})].sort_index()
    for cond in q['conds']:
        lib = {}
        for (ik, ad), g in part.groupby(['inchikey14', 'adduct']):
            if ik == q['true']:
                if cond == 'abs':
                    continue
                rows = list(g.index[~g.tims.values][:12])
            else:
                rows = list(g.index[:12])
            lib[(ik, ad)] = [int(x) for x in rows]
            need.update(lib[(ik, ad)])
        plan.append((q, cond, lib))
LR = ns['read_rows'](need, ['ms2_mzs', 'ms2_normalized_intensities'])
V = {}
for x, (mz, it) in LR.items():
    prec = meta.at[x, 'mass'] + SH[meta.at[x, 'adduct']]
    V[x] = K['_mlibs_spec'](K['_mlibs_clean'](mz, it, prec), prec)
n = same = gi_k = gi_s = 0
bad = []
for q, cond, lib in plan:
    qs = [(K['_mlibs_spec'](K['_mlibs_clean'](mz, it, float(p)), float(p)), a) for mz, it, p, a in q['spectra']]
    lead = leader.get(q['qid']) if q['set'] == 'E' else None
    d = K['mlibs_decide'](qs, {k: [(r, V.get(r)) for r in v] for k, v in lib.items()}, lead)
    s = sim_gate(res[q['qid']], cond, lead)
    n += 1
    gi_k += d['promote'] is not None
    gi_s += s is not None
    if d['promote'] == s:
        same += 1
    else:
        bad.append((q['qid'], cond, d['promote'], s, round(d['s1'], 3)))
print('confirm-half rows', n, 'agree', same, '| gated in: kernel cell', gi_k, 'simulation', gi_s)
print('disagreements', bad[:10])
assert same == n, 'gate differs from the measurement'
print('OK')
