"""Relate every qubit at each snapshot (dqi_stage_snap.py) to the decoder's quantities, and show where failing lanes leave them.

For each snapshot: (a) qubits that are constant over all passing lanes but differ in a failing lane; (b) qubits that are a
GF(2)-affine function of the 12 bits of one field quantity over the passing lanes (syndrome S_j, locator Lambda_i with
Lambda_0 = 1 or monic, evaluator Omega_i likewise, the inverse leading coefficient); for those, how many failing-lane bits
break the fitted function. With about 60 passing lanes a chance fit has probability about 2^-47 per qubit and family.
usage: python dqi_stage_match.py <snap.pkl> <host dir>
"""
import os, sys, pickle
import numpy as np
D = pickle.load(open(sys.argv[1], 'rb')); H = sys.argv[2]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi')]
import kickmix as km
import verify_submission_dqi as V
spec = V.ProblemSpecDQI.benchmark_instance(); T = V.FieldTables(km.GF2Field(spec.degree))
LOG = T.log.astype(np.int64); EXP = T.antilog.astype(np.int64); ORD = int(T.order); DEG = spec.degree
def mul(a, b): return 0 if a == 0 or b == 0 else int(EXP[(LOG[a] + LOG[b]) % ORD])
def inv(a): return int(EXP[(-LOG[a]) % ORD])
def bm(S):
    C = [1]; B = [1]; L = 0; m = 1; b = 1
    for n in range(len(S)):
        d = S[n]
        for i in range(1, L + 1):
            if i < len(C): d ^= mul(C[i], S[n - i])
        if d == 0: m += 1; continue
        coef = mul(d, inv(b)); Tt = C[:]
        C = C + [0] * (len(B) + m - len(C))
        for i, x in enumerate(B): C[i + m] ^= mul(coef, x)
        if 2 * L <= n: L = n + 1 - L; B = Tt; b = d; m = 1
        else: m += 1
    return C[:L + 1]
lanes = D['lanes']; NL = len(lanes)
fails = [i for i, l in enumerate(lanes) if l[0] == 'FAIL']; passes = [i for i, l in enumerate(lanes) if l[0] == 'pass']
PM = sum(1 << i for i in passes)
fam = {}                                    # family name -> per lane list of field values (index -> value)
for i, (_, syn, _) in enumerate(lanes):
    S = [int(x) for x in syn]; C = bm(S); L = len(C) - 1
    Om = [0] * L
    for a, ca in enumerate(C):
        for j in range(L - a): Om[a + j] ^= mul(ca, S[j])
    lead = C[L]; il = inv(lead)
    vals = {('S', j): S[j] for j in range(len(S))}
    for a in range(spec.n // 2 + 2):
        vals[('Lam0', a)] = C[a] if a <= L else 0
        vals[('LamMonic', a)] = mul(C[a], il) if a <= L else 0
        vals[('LamRevIdx', a)] = C[L - a] if a <= L else 0
        vals[('LamMonicRevIdx', a)] = mul(C[L - a], il) if a <= L else 0
        vals[('Om0', a)] = Om[a] if a < L else 0
        vals[('OmMonic', a)] = mul(Om[a], il) if a < L else 0
        vals[('OmRevIdx', a)] = Om[L - 1 - a] if a < L else 0
    vals[('lead', 0)] = lead; vals[('invlead', 0)] = il; vals[('deg', 0)] = L
    for k, v in vals.items(): fam.setdefault(k, [0] * NL)[i] = v
def basis_of(key):
    vec = fam[key]; out = []
    for bit in range(DEG):
        out.append(sum(((vec[l] >> bit) & 1) << l for l in range(NL)))
    out.append((1 << NL) - 1)                 # constant
    piv = []                                  # (pivot bit, full vector), pivots taken on passing lanes only
    for v in out:
        for p, w in piv:
            if (v >> p) & 1: v ^= w
        pv = v & PM
        if pv: piv.append(((pv & -pv).bit_length() - 1, v))
    return piv
B = {k: basis_of(k) for k in fam}
for t in sorted(D['snaps']):
    q = D['snaps'][t]
    const_bad = {f: 0 for f in fails}; fit = {}; brk = {f: 0 for f in fails}; brkq = {f: [] for f in fails}
    for qq, v in q.items():
        pv = v & PM
        if pv == 0 or pv == PM:
            for f in fails:
                if ((v >> f) & 1) != (1 if pv else 0): const_bad[f] += 1
            continue
        for k, piv in B.items():
            r = v
            for p, w in piv:
                if (r >> p) & 1: r ^= w
            if r & PM == 0:
                fit.setdefault(k[0], set()).add(qq)
                for f in fails:
                    if (r >> f) & 1: brk[f] += 1; brkq[f].append((qq, k))
                break
    nonconst = sum(1 for v in q.values() if 0 != v & PM != PM)
    print(f'op {t:>9}: non-constant qubits {nonconst}, explained ' + ', '.join(f'{k}:{len(s)}' for k, s in sorted(fit.items())) +
          ' | fail lanes: constant-qubit breaks ' + str([const_bad[f] for f in fails]) + ' fitted-qubit breaks ' + str([brk[f] for f in fails]), flush=True)
    for f in fails:
        if brkq[f]: print('   lane', f, 'first breaks', sorted(set(k for _, k in brkq[f]))[:8])
