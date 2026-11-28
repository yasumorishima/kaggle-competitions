"""Broad catalogue of rare numeric coincidences in a DQI input (our analysis code): values 0 / 1 / in a small subfield,
and equal pairs, among the syndromes S_j, BM discrepancies d_n, final locator and evaluator coefficients, the error values
and locators X_p = alpha^p, and the ratios v_p / X_p^k for small k; compare failing shots with many random shots.
usage: python dqi_coinc.py <host dir> <fails.jsonl> [random batches]"""
import os, sys, json, collections
import numpy as np
H = sys.argv[1]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi'), os.path.dirname(os.path.abspath(__file__))]
import kickmix as km
import verify_submission_dqi as V
import dqi_fails as F
spec = V.ProblemSpecDQI.benchmark_instance(); T = V.FieldTables(km.GF2Field(spec.degree))
LOG = T.log.astype(np.int64); EXP = T.antilog.astype(np.int64); ORD = int(T.order)
def mul(a, b): return 0 if a == 0 or b == 0 else int(EXP[(LOG[a] + LOG[b]) % ORD])
def inv(a): return int(EXP[(-LOG[a]) % ORD])
def pw(a, k): return 0 if a == 0 else int(EXP[(LOG[a] * k) % ORD])
wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
SUB = {k: {x for x in range(1 << spec.degree) if pw(x, 1 << k) == x} for k in (1, 2, 3, 4, 6)}
def bm(S):
    C = [1]; B = [1]; L = 0; m = 1; b = 1; ds = []
    for n in range(len(S)):
        d = S[n]
        for i in range(1, L + 1):
            if i < len(C): d ^= mul(C[i], S[n - i])
        ds.append(d)
        if d:
            coef = mul(d, inv(b)); Tt = C[:]
            C = C + [0] * (len(B) + m - len(C))
            for i, x in enumerate(B): C[i + m] ^= mul(coef, x)
            if 2 * L <= n: L = n + 1 - L; B = Tt; b = d; m = 1
            else: m += 1
        else: m += 1
    return C[:L + 1], ds, L
def ev(S, pos, vals):
    S = [int(x) for x in S]; C, ds, L = bm(S); E = set()
    Om = [0] * L
    for a, ca in enumerate(C):
        for j in range(L - a): Om[a + j] ^= mul(ca, S[j])
    X = [int(EXP[p % ORD]) for p in pos]
    groups = {'S': S, 'd<L*2': ds[:2 * L], 'Lam': C[1:], 'Om': Om, 'v': list(vals), 'X': X,
              'v/X': [mul(v, inv(x)) for v, x in zip(vals, X)], 'v*X': [mul(v, x) for v, x in zip(vals, X)],
              'v/X^2': [mul(v, inv(pw(x, 2))) for v, x in zip(vals, X)], 'Lam_lead': [C[L]], 'Om_lead': [Om[-1]]}
    for g, xs in groups.items():
        for x in xs:
            if x == 0: E.add((g, '=0'))
            elif x == 1: E.add((g, '=1'))
            else:
                for k in (2, 3, 4): 
                    if x in SUB[k]: E.add((g, f'in GF(2^{k})'))
        c = collections.Counter(xs)
        if any(n > 1 for x, n in c.items() if x): E.add((g, 'equal pair'))
    ps = sorted(pos)
    if any(b - a == 1 for a, b in zip(ps, ps[1:])): E.add(('pos', 'adjacent'))
    if any(p >= spec.m - 2 or p == 0 for p in ps): E.add(('pos', 'edge'))
    if L % 2 == 0: E.add(('L', 'even'))
    return E
fails = []
for line in open(sys.argv[2]):
    d = json.loads(line)
    syn, _, _, _ = F.sample(spec, T, np.random.default_rng(d['seed']), 256, wp)
    fails.append(ev(syn[d['shot']], d['pos'], d['vals']))
cnt = collections.Counter(); N = 0
for seed in range(2000, 2000 + (int(sys.argv[3]) if len(sys.argv) > 3 else 16)):
    syn, _, _, errs = F.sample(spec, T, np.random.default_rng(seed), 256, wp)
    for s in range(256):
        if errs[s] and len(errs[s][0]) >= 20:
            N += 1; cnt.update(ev(syn[s], errs[s][0], errs[s][1]))
print('random shots', N, '| spec n', spec.n, 'm', spec.m, 'max errors', spec.max_errors)
for k in sorted(set(cnt) | set().union(*fails), key=str):
    print(k, 'fails', [int(k in f) for f in fails], f'random {cnt[k] / N:.4f}')
