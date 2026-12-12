"""(own, Q-C v5 design) Classical model: can the F2 BM (v3 form) free its used syndromes, and does it lower the peak?
Checks on shots from the hosts' sampler (organizer code, -I):
  1. erase-oldest relation: after step r >= l the current C (length L) gives sum_{i=0..L} C_i S_{r-l+L-i} = 0, so
     S_{r-l} = C_L^-1 * (...) -- needs C_L != 0 (deg C == L) and the data-dependent shift l-L.  Counts failures.
  2. record-stack growth: max over shots of the pushes made up to step r, against ceil((r+1)/2).
  3. Horiguchi-Koetter form: e_j * Bh(x) * Lambda'(x) * x^k constant over roots (Omega not needed).
  4. live registers per step for v3 (static), lazy allocation, and lazy + freeing.
usage: python3.13 -I dqi_own_f2free_model.py <host dir> <b> <n> <m> <shots>"""
import sys, os, collections
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
H0 = sys.argv[1]; Bf, N, M, SH = map(int, sys.argv[2:6])
sys.argv = [sys.argv[0], H0, str(Bf), str(N), str(M), '1']
import dqi_own_ref as R, numpy as np
mul, inv, apow = R.mul, R.inv, R.apow
l = N // 2; LB = l + 1
spec = R.V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=Bf); T = R.V.FieldTables(R.km.GF2Field(Bf))
syn, mb, ph = R.V.sample_shots(spec, T, np.random.default_rng(5), SH)
fail = collections.Counter(); maxpush = [0] * N; hk = collections.Counter(); tot = 0
for s in range(SH):
    S = [int(v) for v in syn[s]]
    if not any(S): continue
    tot += 1
    C = [1] + [0] * l; Bh = [0] * LB; Bh[1] = 1; L = 0; pushes = 0
    for r in range(N):
        d = S[r]
        for i in range(1, min(r, l) + 1): d ^= mul(C[i], S[r - i])
        ch = int(2 * L <= r and d != 0)
        if 2 * L > r: pushes += 1
        for i in range(1, l + 1): C[i] ^= mul(d, Bh[i])
        dc = inv(d) if ch else 0
        for i in range(0, l + 1): Bh[i] ^= mul(dc, C[i])
        Bh = [Bh[-1]] + Bh[:-1]
        if ch: L = r + 1 - L
        maxpush[r] = max(maxpush[r], pushes)
        if r >= l:
            if C[L] == 0: fail['degC<L'] += 1
            else:
                k = r - l; v = 0
                for i in range(0, L + 1): v ^= mul(C[i], S[k + L - i])
                if v: fail['relation'] += 1
    e = R.decode(S, N, M); dC = R.pderiv(C)
    ks = set()
    for j, v in e.items():
        x = apow(-j); w = mul(mul(v, R.peval(Bh, x)), R.peval(dC, x))
        ks.add(w if w == 0 else (R.LOG[w] - (-j) * 0) )
    # find k with w = x^k for all roots
    ok = None
    for k in range(-N - 2, N + 3):
        if all(mul(mul(v, R.peval(Bh, apow(-j))), R.peval(dC, apow(-j))) == apow(-j * k) for j, v in e.items()): ok = k; break
    hk[ok] += 1
print(f'b={Bf} n={N} shots={tot}: erase-oldest failures {dict(fail)} (steps checked {tot * (N - l)})')
bound = [(r + 2) // 2 for r in range(N)]
print('pushes max by step exceeds ceil((r+1)/2):', any(maxpush[r] > bound[r] for r in range(N)), 'max at end', maxpush[-1])
print('HK exponent k (e*Bh*Lambda\' = x^k):', dict(hk))
# live registers (coefficient registers) per step
prof = {}
for r in range(N):
    static = N + (l + 1) + LB + l
    lazy = N + min(r + 2, l + 1) + min(r + 3, LB) + min(maxpush[r], l)
    free = lazy - max(0, r - l + 1)
    prof[r] = (static, lazy, free)
print('peak regs: static', max(p[0] for p in prof.values()), 'lazy', max(p[1] for p in prof.values()),
      'lazy+free', max(p[2] for p in prof.values()), 'at r =', max(prof, key=lambda r: prof[r][2]))
