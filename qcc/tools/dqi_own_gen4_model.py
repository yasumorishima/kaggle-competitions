"""(own, Q-C v4) Classical bit-level model of the v4 root loop on top of the F2 BM state (100% our code).
Checks, on shots from the hosts' sampler (organizer code, run with -I):
  1. the Itoh-Tsujii chain on views (dqi_own_chain) gives v^-1 for every nonzero v of GF(2^B);
  2. the BM run of v3 (C_0 = 1 implicit, cyclic Bh, record stack, Omega in place) -- as dqi_own_f2bm_model.py;
  3. per root: z = [Lambda(x) == 0] (AND tree), W' = z & W, phase kicked back as the bilinear form
        sum_p parity(a_p . W') * parity(b_p . (a_last)^2) * parity(mp & (alpha^-j * o_p))
     with no product register; the summed phase (plus the classical gauge <g, S>) must equal the hosts' phase bit.
usage: python3.13 -I dqi_own_gen4_model.py <host dir> <b> <n> <m> <shots> [seed]"""
import sys, os, collections
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
H0 = sys.argv[1]; Bf, N, M, SH = map(int, sys.argv[2:6]); SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 11
sys.argv = [sys.argv[0], H0, str(Bf), str(N), str(M), '1']
import dqi_own_ref as R, numpy as np
import dqi_own_chain as CH
mul, inv, apow = R.mul, R.inv, R.apow
l = N // 2; LB = l + 1; W = (N + 2).bit_length() + 1; MASK = (1 << W) - 1
SQ = CH.sq_matrix(Bf, mul); I = CH.ident(Bf)
KT = CH.kara_terms(Bf, lambda a, k: R.EXP[k % R.Q1] if a == 2 else None)
PLAN = CH.chain_plan(Bf)
def par(x): return bin(x).count('1') & 1
SQP = {j: CH.mat_pow(SQ, j) for j in range(Bf)}
FM = {j: [(CH.form_mask(a, SQP[j]), CH.form_mask(b, I), o) for a, b, o in KT] for j in range(Bf)}
FK = [(CH.form_mask(a, I), CH.form_mask(b, SQ), o) for a, b, o in KT]
def vmul_j(x, j, y):      # (x^(2^j)) * y through the same bilinear terms as the circuit
    out = 0
    for fa, fb, o in FM[j]:
        if par(fa & x) & par(fb & y): out ^= o
    return out
def vmul(x, Lx, y, Ly):
    assert Ly is I
    return vmul_j(x, next(j for j in SQP if SQP[j] == Lx), y)
def chain(v):
    a = {1: v}
    for new, i, j, k in PLAN: a[new] = vmul_j(a[i], j, a[k])
    return a[Bf - 1]
def phase_kick(w, last, mp, c):
    s = 0
    for fa, fb, o in FK:
        s ^= par(fa & w) & par(fb & last) & par(mp & mul(c, o))
    return s

# 1. chain
for v in range(1, 1 << Bf):
    assert vmul(chain(v), SQ, 1, I) == inv(v), v
print(f'chain: {len(PLAN)} products, inverse exact on all {(1 << Bf) - 1} nonzero elements')

def bm(S):   # identical to dqi_own_f2bm_model.run (v3 BM form)
    S = list(S); C = [1] + [0] * l; Bh = [0] * LB; Bh[1] = 1; dl = 0; rec = [0] * l
    for r in range(N):
        d = S[r]
        for i in range(1, min(r, l) + 1): d ^= mul(C[i], S[r - i])
        sgn = (dl >> (W - 1)) & 1; ch = int((not sgn) and d != 0)
        for i in range(1, l + 1): C[i] ^= mul(d, Bh[i])
        dc = inv(d) if ch else 0
        for i in range(0, l + 1): Bh[i] ^= mul(dc, C[i])
        Bh = [Bh[-1]] + Bh[:-1]
        if sgn:
            if rec[-1]: return None
            rec = [rec[-1]] + rec[:-1]; rec[0] = d; d = 0
        if ch: d ^= inv(Bh[1]) if Bh[1] else 0
        if d: return None
        dl = (~dl) & MASK if ch else (dl + 1) & MASK
    for k in reversed(range(l)):
        for i in range(1, k + 1): S[k] ^= mul(C[i], S[k - i])
    return C, S[:l]

spec = R.V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=Bf); T = R.V.FieldTables(R.km.GF2Field(Bf))
syn, mb, ph = R.V.sample_shots(spec, T, np.random.default_rng(SEED), SH)
J0 = list(range(N)); ROOTS = [j for j in range(M) if j not in J0]
Gt = {j: np.vstack([R.mulmat(apow((i + 1) * j)) for i in range(N)]) for j in range(M)}
K = R.gf2_solve(np.hstack([Gt[j] for j in J0]).T.copy(), np.eye(N * Bf, dtype=np.uint8))
bad = collections.Counter()
for s in range(SH):
    S = [int(v) for v in syn[s]]; Mv = [int(v) for v in mb[s]]
    mJ0 = np.array([(Mv[j] >> k) & 1 for j in J0 for k in range(Bf)], np.uint8); g = (K @ mJ0) % 2
    p = sum(int(g[i * Bf + r]) * ((S[i] >> r) & 1) for i in range(N) for r in range(Bf)) & 1
    out = bm(S)
    if out is None: bad['bm'] += 1; continue
    C, Om = out
    for j in ROOTS:
        x = apow(-j)
        lam = 0; O = 0; w = 0
        for k in range(l + 1):
            t = mul(C[k], apow(-j * k)); lam ^= t
            if k % 2: O ^= t
        for k in range(l): w ^= mul(Om[k], apow(-j * k))
        z = int(lam == 0); wq = w if z else 0
        mp = (Mv[j] >> 0) ^ int(''.join(str(int(b)) for b in reversed((Gt[j].T @ g) % 2)), 2)
        p ^= phase_kick(wq, chain(O), mp, apow(-j))
    bad['phase'] += p != int(ph[s])
print(f'b={Bf} n={N} m={M} shots={SH}: mismatches {dict(bad) or 0}')
sys.exit(1 if sum(bad.values()) else 0)
