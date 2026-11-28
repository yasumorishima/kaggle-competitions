"""Fit qubits to extended-Euclid quantities of (x^n, S(x)) GF(2)-affinely over passing lanes at chosen snapshots
(our analysis code). Quantities per step k: remainder r_k, Bezout t_k, quotient q_k coefficients; with exact division
('div') or cross-multiplied without inverses ('nodiv'); S in natural or reversed order. Prints, per snapshot, the fitted
families and the earliest step a failing lane breaks.
usage: python dqi_euc_fit.py <snap.pkl> <host dir> <snapshot ops comma list>"""
import os, sys, pickle, collections
import numpy as np
D = pickle.load(open(sys.argv[1], 'rb')); H = sys.argv[2]; WANT = [int(x) for x in sys.argv[3].split(',')]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi')]
import kickmix as km
import verify_submission_dqi as V
spec = V.ProblemSpecDQI.benchmark_instance(); T = V.FieldTables(km.GF2Field(spec.degree))
LOG = T.log.astype(np.int64); EXP = T.antilog.astype(np.int64); ORD = int(T.order); DEG = spec.degree
def mul(a, b): return 0 if a == 0 or b == 0 else int(EXP[(LOG[a] + LOG[b]) % ORD])
def inv(a): return int(EXP[(-LOG[a]) % ORD])
def trim(p):
    p = p[:]
    while p and p[-1] == 0: p.pop()
    return p
def padd(a, b):
    out = [0] * max(len(a), len(b))
    for i, x in enumerate(a): out[i] ^= x
    for i, x in enumerate(b): out[i] ^= x
    return trim(out)
def pscale(a, c, sh=0): return trim([0] * sh + [mul(c, x) for x in a])
def pmul(a, b):
    out = [0] * (len(a) + len(b))
    for i, x in enumerate(a):
        for j, y in enumerate(b): out[i + j] ^= mul(x, y)
    return trim(out)
def euclid(S, mode, tag):
    n = len(S); out = {}
    a = [0] * n + [1]; b = trim(S[:]); ta = []; tb = [1]; k = 0
    while b and len(b) - 1 >= n // 2 and k < 80:
        if mode == 'div':
            qpoly = [0] * (len(a) - len(b) + 1); r = a[:]
            while r and len(r) >= len(b):
                c = mul(r[-1], inv(b[-1])); sh = len(r) - len(b); qpoly[sh] ^= c
                r = padd(r, pscale(b, c, sh))
            t = padd(ta, pmul(qpoly, tb))
        else:                                   # no inverses: r = lead(b) a - lead(a) x^sh b, repeated until deg r < deg b
            r = a[:]; t = ta[:]; qpoly = []
            while r and len(r) >= len(b):
                sh = len(r) - len(b); lb, lr = b[-1], r[-1]
                r = padd(pscale(r, lb), pscale(b, lr, sh)); t = padd(pscale(t, lb), pscale(tb, lr, sh))
        for i in range(n + 1):
            out[(tag + 'r', k, i)] = r[i] if i < len(r) else 0
            out[(tag + 't', k, i)] = t[i] if i < len(t) else 0
        for i, x in enumerate(qpoly): out[(tag + 'q', k, i)] = x
        a, b, ta, tb = b, r, tb, t; k += 1
    return out
lanes = D['lanes']; NL = len(lanes)
Q = []
for l in lanes:
    s = [int(x) for x in l[1]]; o = {}
    for mode in ('div', 'nodiv'):
        o.update(euclid(s, mode, mode[0] + 'N')); o.update(euclid(s[::-1], mode, mode[0] + 'R'))
    Q.append(o)
PM = sum(1 << i for i in range(3, NL))
keys = set(Q[3])
for o in Q[4:]: keys &= set(o)
B = {}
for k in keys:
    vec = [Q[l].get(k, 0) for l in range(NL)]
    if len(set(vec[3:])) < 3: continue
    piv = []
    for v in [sum(((vec[l] >> bit) & 1) << l for l in range(NL)) for bit in range(DEG)] + [(1 << NL) - 1]:
        for p, w in piv:
            if (v >> p) & 1: v ^= w
        if v & PM: piv.append((((v & PM) & -(v & PM)).bit_length() - 1, v))
    B[k] = piv
print('candidate quantities', len(B), flush=True)
for t in WANT:
    q = D['snaps'][t]; fit = collections.Counter(); brk = collections.defaultdict(list)
    for qq, v in q.items():
        if 0 == v & PM or v & PM == PM: continue
        for k, piv in B.items():
            r = v
            for p, w in piv:
                if (r >> p) & 1: r ^= w
            if r & PM == 0:
                fit[(k[0], k[1])] += 1
                for f in range(3):
                    if (r >> f) & 1: brk[f].append(k)
                break
    print(f'op {t}: fitted {sum(fit.values())}: ' + ', '.join(f'{a}{n}:{c}' for (a, n), c in sorted(fit.items())[:30]) +
          f' | fail lanes broken (first 4): {[sorted(brk[f])[:4] for f in range(3)]}', flush=True)
