"""(own, Q-C v5) Classical check: in the v3 BM form the change bit of step r is recoverable from the state right after the
cyclic shift of step r: with Bh a cyclic buffer, Bh[1] can hold a wrapped coefficient, but only when delta >= 0 and the new delta is negative,
ch = [delta_(r+1) < 0] and [Bh[1] != 0] (so the n change bits need not be stored: recompute them).  Also checks
that d_clear needs no change bit (inv(0) = 0 in our chain).
usage: python3.13 -I dqi_own_chb_model.py <host dir> <b> <n> <m> <shots>"""
import sys, os, collections
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
H0 = sys.argv[1]; Bf, N, M, SH = map(int, sys.argv[2:6])
sys.argv = [sys.argv[0], H0, str(Bf), str(N), str(M), '1']
import dqi_own_ref as R, numpy as np
mul, inv = R.mul, R.inv
l = N // 2; LB = l + 1; W = (N + 2).bit_length() + 1; MASK = (1 << W) - 1
spec = R.V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=Bf); T = R.V.FieldTables(R.km.GF2Field(Bf))
syn, mb, ph = R.V.sample_shots(spec, T, np.random.default_rng(7), SH)
bad = collections.Counter(); steps = 0
for s in range(SH):
    S = [int(v) for v in syn[s]]
    C = [1] + [0] * l; Bh = [0] * LB; Bh[1] = 1; dl = 0
    for r in range(N):
        d = S[r]
        for i in range(1, min(r, l) + 1): d ^= mul(C[i], S[r - i])
        sgn = (dl >> (W - 1)) & 1; ch = int((not sgn) and d != 0)
        for i in range(1, l + 1): C[i] ^= mul(d, Bh[i])
        dc = inv(d) if ch else 0
        for i in range(0, l + 1): Bh[i] ^= mul(dc, C[i])
        Bh = [Bh[-1]] + Bh[:-1]
        steps += 1
        dl1 = (~dl) & MASK if ch else (dl + 1) & MASK; neg1 = (dl1 >> (W - 1)) & 1
        if ch != int(neg1 and Bh[1] != 0): bad[f"ch{ch}_r{r}"] += 1
        if ch and d != inv(Bh[1]): bad['dclear'] += 1
        dl = (~dl) & MASK if ch else (dl + 1) & MASK
print(f'b={Bf} n={N} shots={SH} steps={steps}: mismatches {dict(bad) or 0}')
sys.exit(1 if bad else 0)
