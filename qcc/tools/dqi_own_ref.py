"""(own, Q-C) Classical reference for our own DQI decoder design. Checks, on shots drawn by the hosts' sampler:
  1. Sugiyama EEA on (x^n, S) -> sigma, omega; Chien roots; Forney values: decoded error == sampled error,
     and parity(e & M) == the hosts' phase bit.
  2. the classical gauge: g (n*b bits) zeroes M on n chosen positions J0, and
     phase == <g, S> xor sum_{j not in J0} <M'_j, e_j>   (so only m - n roots need a quantum test)
  3. omega' = omega * (sigma')^{-1} mod sigma gives e_j = omega'(X_j^{-1}) at every root (no per-root division).
Field: GF(2^b) with the kickmix modulus, alpha = 2; S_i = sum_j e_j alpha^{(i+1) j}.
usage: python3.13 -I dqi_own_ref.py <host dir> <b> <n> <m> <shots> [seed]"""
import sys, os
import numpy as np
H, B, N, M, SH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 1
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi')]
import kickmix as km
import verify_submission_dqi as V   # hosts' sampler (organizer code, run with -I)

MOD = km.GF2Field(B).modulus; Q1 = (1 << B) - 1
EXP = [0] * (2 * Q1); LOG = [0] * (1 << B); x = 1
for i in range(Q1):
    EXP[i] = EXP[i + Q1] = x; LOG[x] = i; x <<= 1
    if x >> B: x ^= MOD
def mul(a, b): return 0 if a == 0 or b == 0 else EXP[LOG[a] + LOG[b]]
def inv(a): return EXP[(Q1 - LOG[a]) % Q1]
def apow(k): return EXP[k % Q1]
# polynomials: lists of coefficients, index = power
def trim(p):
    while p and p[-1] == 0: p.pop()
    return p
def deg(p): return len(trim(list(p))) - 1
def padd(p, q):
    r = [0] * max(len(p), len(q))
    for i, c in enumerate(p): r[i] ^= c
    for i, c in enumerate(q): r[i] ^= c
    return trim(r)
def pmul(p, q):
    r = [0] * (len(p) + len(q))
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q): r[i + j] ^= mul(a, b)
    return trim(r)
def pdivmod(a, b):
    a = trim(list(a)); db = deg(b); il = inv(b[db]); q = [0] * max(1, len(a) - db)
    while deg(a) >= db and a:
        k = deg(a) - db; c = mul(a[-1], il); q[k] ^= c
        a = padd(a, [0] * k + [mul(c, t) for t in b])
    return trim(q), a
def peval(p, xv):
    r = 0
    for c in reversed(p): r = mul(r, xv) ^ c
    return r
def pderiv(p): return trim([p[i] if i % 2 == 1 else 0 for i in range(1, len(p))])
def pinv_mod(a, mod):   # a^{-1} mod `mod` by EEA
    r0, r1, t0, t1 = list(mod), trim(list(a)), [], [1]
    while deg(r1) > 0:
        q, r = pdivmod(r0, r1); r0, r1 = r1, r; t0, t1 = t1, padd(t0, pmul(q, t1))
    c = inv(r1[0]); return [mul(c, t) for t in t1]

def sugiyama(S, n):
    l = n // 2
    r0, r1 = [0] * n + [1], trim(list(S)); t0, t1 = [], [1]
    while deg(r1) >= l:
        q, r = pdivmod(r0, r1); r0, r1 = r1, r; t0, t1 = t1, padd(t0, pmul(q, t1))
    return t1, r1   # sigma (up to a scalar), omega (same scalar)

def decode(S, n, m):
    if not any(S): return {}
    sig, om = sugiyama(S, n)
    ds = pderiv(sig); e = {}
    for j in range(m):
        xi = apow(-j)
        if peval(sig, xi) == 0: e[j] = mul(peval(om, xi), inv(peval(ds, xi)))
    return e

def mulmat(c):   # 12x12 (B x B) GF(2) matrix of y -> c*y, columns = images of basis bits
    return np.array([[(mul(c, 1 << k) >> r) & 1 for k in range(B)] for r in range(B)], np.uint8)

def gf2_solve(A, rhs):   # A (k x k) over GF(2), rhs (k x t) -> X with A X = rhs
    A = A.copy() % 2; R = rhs.copy() % 2; k = A.shape[0]; row = 0; piv = []
    for col in range(k):
        p = next((r for r in range(row, k) if A[r, col]), None)
        assert p is not None, 'singular'
        A[[row, p]] = A[[p, row]]; R[[row, p]] = R[[p, row]]
        for r in range(k):
            if r != row and A[r, col]: A[r] ^= A[row]; R[r] ^= R[row]
        row += 1
    return R

def main():
    spec = V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=B)
    T = V.FieldTables(km.GF2Field(B)); assert [int(v) for v in T.antilog[:Q1]] == EXP[:Q1]
    syn, mb, ph = V.sample_shots(spec, T, np.random.default_rng(SEED), SH)
    # gauge: <g, S> = sum_j <G_j^T g, e_j>, G_j = [mulmat(alpha^{(i+1)j})]_i stacked -> choose J0 = first n positions
    J0 = list(range(N)); rest = [j for j in range(M) if j not in J0]
    Gt = {j: np.vstack([mulmat(apow((i + 1) * j)) for i in range(N)]) for j in range(M)}   # (n*B) x B : g-bits -> ...
    # <g, S_i> with S_i = sum_j alpha^{(i+1)j} e_j : contribution to e_j bit k = sum_i sum_r g_{i,r} [mulmat]_{r,k}
    A = np.hstack([Gt[j] for j in J0])            # (nB) x (nB): column (j,k) = coefficient of e_j bit k
    K = gf2_solve(A.T.copy(), np.eye(N * B, dtype=np.uint8))   # g = K @ M_J0  (solves A^T g = M_J0)
    bad = 0; badg = 0; badw = 0; nroots = []
    for s in range(SH):
        S = [int(v) for v in syn[s]]; Mv = [int(v) for v in mb[s]]
        e = decode(S, N, M)
        par = sum(bin(v & Mv[j]).count('1') for j, v in e.items()) & 1
        bad += par != int(ph[s])
        # gauge check
        mJ0 = np.array([(Mv[j] >> k) & 1 for j in J0 for k in range(B)], np.uint8)
        g = (K @ mJ0) % 2
        gS = sum(int(g[i * B + r]) * ((S[i] >> r) & 1) for i in range(N) for r in range(B)) & 1
        p2 = gS
        for j, v in e.items():
            if j in J0: continue
            Mj = np.array([(Mv[j] >> k) & 1 for k in range(B)], np.uint8)
            Mp = (Mj + Gt[j].T @ g) % 2
            p2 ^= int(sum(int(Mp[k]) * ((v >> k) & 1) for k in range(B)) & 1)
        badg += p2 != int(ph[s])
        # omega' check
        if e:
            sig, om = sugiyama(S, N)
            if deg(sig) >= 1:
                ds = pderiv(sig)
                omp = pdivmod(pmul(om, pinv_mod(pdivmod(ds, sig)[1], sig)), sig)[1] if deg(sig) > 1 else \
                    [mul(peval(om, 0), inv(ds[0]))] if ds else [0]
                for j, v in e.items():
                    badw += peval(omp, apow(-j)) != v
    print(f'b={B} n={N} m={M} shots={SH}: phase mismatches {bad}, gauge mismatches {badg}, omega\' mismatches {badw}')
    return bad + badg + badw

if __name__ == '__main__':
    sys.exit(1 if main() else 0)
