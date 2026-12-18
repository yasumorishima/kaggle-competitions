"""(own, Q-C F2) classical reversible model of 'BM consuming syndromes' on hosts'-sampler shots.
Checks the two things F2 needs:
 (1) static drop schedule: at iteration r, S_k with k < r - l is no longer read by any future discrepancy (L <= l);
     dropping it reversibly uses the backward LFSR step S_{k} = C_L^{-1}(S_{k+L} + sum_{i<L} C_i S_{k+L-i}),
     which needs deg C == L at that time -> count the drops that are impossible.
 (2) recoverability of the scalars d of non-length-change steps from the local state: for each such step, count how
     many predecessor states C = C' + e*Bhat (e over the whole field) are consistent with (C', Bhat, L, S) -- if >1,
     the step must keep d as a record (or recover it later).
Also reports the max state size (registers) of F2: kept syndromes + C + Bhat (+ worst-case records).
usage: python3.13 -I dqi_own_f2model.py <host dir> <b> <n> <m> <shots>"""
import sys, os
H0, B, N, M, SH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], H0, str(B), str(N), str(M), '1']
import dqi_own_ref as R
import numpy as np
mul, inv = R.mul, R.inv
L_ = N // 2
spec = R.V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=B); T = R.V.FieldTables(R.km.GF2Field(B))
syn, mb, ph = R.V.sample_shots(spec, T, np.random.default_rng(51), SH)
tot = 0; bad_drop = 0; drops = 0; nonchg = 0; ambiguous = 0; maxrec = 0; maxstate = 0; maxL = 0
for s0 in range(SH):
    S = [int(v) for v in syn[s0]]
    if not any(S): continue
    tot += 1
    C = [1]; Bh = [0, 1]; L = 0; rec = 0; dropped = 0
    for r in range(N):
        d = 0
        for i in range(min(L, r) + 1):
            if i < len(C): d ^= mul(C[i], S[r - i])
        if d == 0:
            Bh = [0] + Bh
        else:
            newC = R.padd(C, [mul(d, t) for t in Bh])
            if 2 * L <= r:
                di = inv(d); Bh = [0] + [mul(di, t) for t in C]; L = r + 1 - L
            else:
                nonchg += 1; rec += 1
                # predecessors consistent with (newC, Bh_old, L, S): C = newC + e*Bh must have disc at r == e and
                # generate S_0..S_{r-1}: any e works by construction -> ambiguous unless something else pins it
                ambiguous += 1
                Bh = [0] + Bh
            C = newC
        maxL = max(maxL, L)
        # static drop schedule: drop S_k for k < r - l (after this iteration)
        while dropped < r - L_ :
            k = dropped
            if R.deg(C) != L or L == 0 or k + L >= N: bad_drop += 1
            drops += 1; dropped += 1
        state = (N - dropped) + (len(R.trim(list(C)))) + len(R.trim(list(Bh)))
        maxstate = max(maxstate, state + rec)
        maxrec = max(maxrec, rec)
print(f'b={B} n={N} shots={tot}: max L {maxL}; drops {drops} of which impossible (deg C != L) {bad_drop}; '
      f'non-change steps {nonchg/tot:.1f}/shot, all {ambiguous/tot:.1f} ambiguous from local state; '
      f'max records {maxrec}; max F2 state with records {maxstate} registers (n={N})')
