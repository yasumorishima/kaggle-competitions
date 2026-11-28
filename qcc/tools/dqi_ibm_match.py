"""Fit qubits to the inversionless Berlekamp-Massey state (raw C, B, gamma, d at every step n), GF(2)-affinely over the
passing lanes, at each snapshot of dqi_stage_snap.py; report for each fitted quantity the failing lanes that break it,
and the earliest step whose quantity a failing lane breaks (our analysis code).
usage: python dqi_ibm_match.py <snap.pkl> <host dir> [variant: ibm|ribm_rev]"""
import os, sys, pickle, collections
import numpy as np
D = pickle.load(open(sys.argv[1], 'rb')); H = sys.argv[2]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi')]
import kickmix as km
import verify_submission_dqi as V
spec = V.ProblemSpecDQI.benchmark_instance(); T = V.FieldTables(km.GF2Field(spec.degree))
LOG = T.log.astype(np.int64); EXP = T.antilog.astype(np.int64); ORD = int(T.order); DEG = spec.degree
def mul(a, b): return 0 if a == 0 or b == 0 else int(EXP[(LOG[a] + LOG[b]) % ORD])
VAR = sys.argv[3] if len(sys.argv) > 3 else 'ibm'
def ibm(S):
    out = {}; C = [1]; B = [1]; L = 0; g = 1; n2 = len(S) // 2 + 2
    for n in range(len(S)):
        d = 0
        for i in range(len(C)):
            if n - i >= 0: d ^= mul(C[i], S[n - i])
        xB = [0] + B
        Cn = [0] * max(len(C), len(xB))
        for i, x in enumerate(C): Cn[i] ^= mul(g, x)
        for i, x in enumerate(xB): Cn[i] ^= mul(d, x)
        if d and 2 * L <= n: B = C; L = n + 1 - L; g = d
        else: B = xB
        C = Cn[:n2]; B = B[:n2]
        out[('d', n, 0)] = d; out[('g', n, 0)] = g
        for i in range(n2):
            out[('C', n, i)] = C[i] if i < len(C) else 0
            out[('B', n, i)] = B[i] if i < len(B) else 0
    return out
lanes = D['lanes']; NL = len(lanes)
S_of = [([int(x) for x in l[1]][::-1] if VAR == 'ribm_rev' else [int(x) for x in l[1]]) for l in lanes]
Q = [ibm(s) for s in S_of]
keys = list(Q[0])
PM = sum(1 << i for i in range(3, NL))
B = {}
for k in keys:
    vec = [Q[l][k] for l in range(NL)]
    if len(set(vec[3:])) < 3: continue
    piv = []
    for v in [sum(((vec[l] >> bit) & 1) << l for l in range(NL)) for bit in range(DEG)] + [(1 << NL) - 1]:
        for p, w in piv:
            if (v >> p) & 1: v ^= w
        if v & PM: piv.append((((v & PM) & -(v & PM)).bit_length() - 1, v))
    B[k] = piv
print('candidate quantities', len(B), flush=True)
for t in sorted(D['snaps']):
    q = D['snaps'][t]; fit = collections.Counter(); brk = collections.defaultdict(set)
    for qq, v in q.items():
        if 0 == v & PM or v & PM == PM: continue
        for k, piv in B.items():
            r = v
            for p, w in piv:
                if (r >> p) & 1: r ^= w
            if r & PM == 0:
                fit[(k[0], k[1])] += 1
                for f in range(3):
                    if (r >> f) & 1: brk[f].add(k[1])
                break
    if fit:
        steps = sorted(set(n for _, n in fit))
        print(f'op {t}: fitted qubits {sum(fit.values())} kinds {sorted(set(a for a, _ in fit))} steps {steps[0]}..{steps[-1]} ({len(steps)})'
              f' | fail lanes earliest broken step {[min(brk[f]) if brk[f] else None for f in range(3)]}', flush=True)
