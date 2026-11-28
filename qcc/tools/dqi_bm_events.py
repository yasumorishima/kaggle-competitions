"""Catalogue rare events in the Berlekamp-Massey run of DQI syndromes: zero coefficients of the running locator C and of
the previous locator B inside their degree range, d_n = b (coef 1), and the Euclid remainders' coefficients; compare the
failing shots with many random shots (our analysis code; uses the hosts' verifier module for sampling only).
usage: python dqi_bm_events.py <host dir> <fails.jsonl> [n random batches of 256]"""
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
wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
def events(S):
    ev = set(); C = [1]; B = [1]; L = 0; m = 1; b = 1
    for n in range(len(S)):
        d = S[n]
        for i in range(1, L + 1):
            if i < len(C): d ^= mul(C[i], S[n - i])
        if d and d == b: ev.add(('d=b', n % 2))
        if d:
            coef = mul(d, inv(b)); Tt = C[:]
            C = C + [0] * (len(B) + m - len(C))
            for i, x in enumerate(B): C[i + m] ^= mul(coef, x)
            if 2 * L <= n: L = n + 1 - L; B = Tt; b = d; m = 1
            else: m += 1
        else: m += 1
        for i in range(1, L + 1):
            if i >= len(C) or C[i] == 0: ev.add(('C_i=0', 'top' if i == L else ('i=1' if i == 1 else 'mid')))
        LB = len(B) - 1
        while LB > 0 and B[LB] == 0: LB -= 1
        for i in range(1, len(B)):
            if B[i] == 0 and i < LB: ev.add(('B_i=0', 'mid'))
    # Euclid on x^n and S(x) (both orders): remainders' coefficients that are zero inside the degree range
    for rev in (False, True):
        s = [int(x) for x in S]; s = s[::-1] if rev else s
        a = [0] * len(s) + [1]; bb = s[:]
        while len(bb) and bb[-1] == 0: bb.pop()
        k = 0
        while len(bb) - 1 >= len(s) // 2 and k < 200:
            k += 1
            r = a[:]
            while len(r) >= len(bb):
                c = mul(r[-1], inv(bb[-1])); sh = len(r) - len(bb)
                for i, x in enumerate(bb): r[i + sh] ^= mul(c, x)
                while len(r) and r[-1] == 0: r.pop()
                if not r: break
            for i, x in enumerate(r[:-1]):
                if x == 0: ev.add(('eucl_r_i=0', 'rev' if rev else 'nat', 'low' if i == 0 else ('next' if i == len(r) - 2 else 'mid')))
            a, bb = bb, r
    return ev
fails = []
for line in open(sys.argv[2]):
    d = json.loads(line)
    syn, _, _, _ = F.sample(spec, T, np.random.default_rng(d['seed']), 256, wp)
    fails.append(events([int(x) for x in syn[d['shot']]]))
cnt = collections.Counter(); N = 0
for seed in range(1000, 1000 + int(sys.argv[3]) if len(sys.argv) > 3 else 1008):
    syn, _, _, errs = F.sample(spec, T, np.random.default_rng(seed), 256, wp)
    for s in range(256):
        if errs[s] and len(errs[s][0]) >= 20:
            N += 1; cnt.update(events([int(x) for x in syn[s]]))
allk = set(cnt) | set().union(*fails)
print('random shots', N)
for k in sorted(allk, key=str):
    print(k, 'fail lanes', [int(k in f) for f in fails], f'random rate {cnt[k] / N:.4f}')
