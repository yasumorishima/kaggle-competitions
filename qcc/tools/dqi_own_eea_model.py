"""(own, Q-C step 1) Classical reversible models of two key-equation solvers, on shots from the hosts' sampler.

A. one-coefficient steps (Berlekamp-Massey / Bernstein-Yang divstep family, n fixed iterations):
   C <- C - d*Bhat ; on a length change (Bhat <- x*C/d). The scalar d of a step can be read back from the new state only
   on a length change (1/d = coefficient x^1 of the new Bhat, since C(0)=1); on the other steps with d != 0 it is lost,
   so a reversible circuit must keep it (b bits) -> we count those steps.
B. quotient-level synchronized EEA on (x^n, S): (r_{i-1}, r_i, t_{i-1}, t_i) -> (r_i, r_{i+1}, t_i, t_{i+1}).
   Claim checked here: the step needs no history, because q_i = t_{i+1} div t_i and t_{i-1} = t_{i+1} mod t_i
   (deg t_{i-1} < deg t_i), and r_{i-1} = q_i r_i + r_{i+1}.  We check the identities on every step and count the
   GF(2^b) multiplications / inversions of both models.
usage: python3.13 -I dqi_own_eea_model.py <host dir> <b> <n> <m> <shots> [seed]"""
import sys, os, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H, B, N, M, SH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 1
sys.argv = [sys.argv[0], H, str(B), str(N), str(M), '1']
import dqi_own_ref as R   # our field / polynomial helpers
V, km = R.V, R.km
mul, inv, deg, padd, pmul, pdivmod, trim = R.mul, R.inv, R.deg, R.padd, R.pmul, R.pdivmod, R.trim

def bm(S, n):
    C, Bh, L, lost, mults, invs = [1], [0, 1], 0, 0, 0, 0   # Bhat = x*B/b with B=1,b=1
    for r in range(n):
        d = 0
        for i in range(min(L, r) + 1):
            if i < len(C): d ^= mul(C[i], S[r - i]); mults += 1
        if d == 0:
            Bh = [0] + Bh; continue
        newC = padd(C, [mul(d, t) for t in Bh]); mults += len(Bh)
        if 2 * L <= r:
            dinv = inv(d); invs += 1
            Bh = [0] + [mul(dinv, t) for t in C]; mults += len(C); L = r + 1 - L
            assert Bh[1] == dinv   # recoverable scalar on a length change
        else:
            Bh = [0] + Bh; lost += 1
        C = newC
    return C, L, lost, mults, invs

def eea(S, n):
    l = n // 2
    r0, r1, t0, t1 = [0] * n + [1], trim(list(S)), [], [1]
    steps, qdeg, mults, invs, ok = 0, collections.Counter(), 0, 0, True
    while deg(r1) >= l:
        q, r = pdivmod(r0, r1)
        invs += 1; mults += (len(q)) * (deg(r1) + 1)            # remainder micro-steps (one inverse of lc(r1) per step)
        t2 = padd(t0, pmul(q, t1)); mults += len(q) * len(t1)   # cofactor update
        q2, t0b = pdivmod(t2, t1); mults += len(q2) * len(t1)   # quotient recovered from cofactors (uncompute q)
        ok &= (q2 == q) and (trim(list(t0b)) == trim(list(t0))) and (padd(pmul(q, r1), r) == trim(list(r0)))
        qdeg[deg(q)] += 1; steps += 1
        r0, r1, t0, t1 = r1, r, t1, t2
    return t1, r1, steps, qdeg, mults, invs, ok

def main():
    spec = V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=B)
    T = V.FieldTables(km.GF2Field(B))
    syn, mb, ph = V.sample_shots(spec, T, np.random.default_rng(SEED), SH)
    tot = collections.Counter(); qd = collections.Counter(); bad = 0
    for s in range(SH):
        S = [int(v) for v in syn[s]]
        if not any(S): continue
        C, L, lost, m1, i1 = bm(S, N)
        sig, om, steps, qdeg, m2, i2, ok = eea(S, N)
        c0 = inv(sig[0]); same = [mul(c0, x) for x in sig] == C   # both give the same locator (normalised)
        bad += (not ok) or (not same)
        tot['shots'] += 1; tot['bm_lost'] += lost; tot['bm_mults'] += m1; tot['bm_invs'] += i1
        tot['eea_steps'] += steps; tot['eea_mults'] += m2; tot['eea_invs'] += i2; qd.update(qdeg)
    k = tot['shots']
    print(f'b={B} n={N} m={M} shots={k}: identity/locator failures {bad}')
    print(f'  A (BM/divstep): steps whose scalar is lost {tot["bm_lost"]/k:.1f} of {N} -> history {tot["bm_lost"]/k*B:.0f} qubits '
          f'(worst case {N*B}); mults {tot["bm_mults"]/k:.0f}, inversions {tot["bm_invs"]/k:.1f}')
    print(f'  B (EEA):  quotient steps {tot["eea_steps"]/k:.1f}, history 0; mults {tot["eea_mults"]/k:.0f}, inversions {tot["eea_invs"]/k:.1f}; '
          f'quotient degrees {dict(sorted(qd.items()))}')
    return bad

if __name__ == '__main__':
    sys.exit(1 if main() else 0)
