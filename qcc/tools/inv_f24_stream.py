# 12-08 result: no cubic fit at any of 1,087 times (24563-35426 every 10 lines, 9,000 samples on the b2124 branch).
# streaming cubic-fit scan of f24 (q24 at its HMR line 24563) over live qubits at lines [lo,hi] every <step>; no snapshots on disk
import sys, numpy as np, itertools, time
sys.path.insert(0, sys.argv[1]); import trace as T
kmx = sys.argv[2]; lo, hi, step = (int(x) for x in sys.argv[3].split(',')); NS = int(sys.argv[4])
lines = open(kmx).read().split('\n'); lnum = []
for i, ln in enumerate(lines, 1):
    t = ln.split()
    if not t or t[0] in ('APPEND_TO_REGISTER','REGISTER'): continue
    lnum.append(i)
ops = T.parse(kmx)
rng = np.random.default_rng(1)
xs = np.unique(np.concatenate([np.arange(1, 2049), rng.integers(1, T.MAXX+1, 22000)])).astype(np.int64); n = len(xs)
tr = T.Tracer(xs, 36, 3000, rng)
bits = lambda v: np.unpackbits(v.view(np.uint8), bitorder='little')[:n]
def fit(A, g, sel, deg=3):
    V = [i for i in range(36) if 0 < A[i][sel].mean() < 1]
    mons = [()]
    for d in range(1, deg+1): mons += list(itertools.combinations(V, d))
    M = np.empty((len(sel), len(mons)+1), np.uint8)
    for j, m in enumerate(mons):
        v = np.ones(len(sel), np.uint8)
        for i in m: v &= A[i][sel]
        M[:, j] = v
    M[:, -1] = g[sel]
    Aug = np.packbits(M, axis=1, bitorder='little'); k = len(mons); r = 0; piv = []
    gb = lambda R, c: (R[:, c >> 3] >> (c & 7)) & 1
    for c in range(k):
        nz = np.flatnonzero(gb(Aug[r:], c))
        if not len(nz): continue
        p = r + nz[0]; Aug[[r, p]] = Aug[[p, r]]
        h = np.flatnonzero(gb(Aug, c)); h = h[h != r]; Aug[h] ^= Aug[r]; piv.append(c); r += 1
        if r == len(sel): break
    rhs = gb(Aug, k); inc = int(rhs[r:].sum())
    used = None
    if inc == 0:
        co = np.zeros(k, np.uint8)
        for i, pc in enumerate(piv): co[pc] = rhs[i]
        used = [mons[i] for i in range(k) if co[i]]
    return len(V), len(mons), r, inc, used
f24 = None; t0 = time.time(); nt = 0
for j, (op, a, c) in enumerate(ops):
    L = lnum[j]
    if L == 24563:
        f24 = bits(tr.q[24])
    tr.step(op, a, c)
    if L == 24563:
        br = np.flatnonzero(bits(tr.b[2124]) == 1)
        sel = br[np.random.default_rng(0).permutation(len(br))[:NS]]
    if f24 is not None and lo <= L <= hi and (L - lo) % step == 0:
        A = np.array([bits(tr.q[i]) for i in range(36)], np.uint8)
        nv, k, r, inc, used = fit(A, f24, sel); nt += 1
        if used is not None:
            cub = [m for m in used if len(m) == 3]
            print('FIT after line', L, ' '.join([op]+a), 'vars', nv, 'cubic', cub, 'quad', [m for m in used if len(m) == 2], 'lin', [m for m in used if len(m) == 1], 'const', () in used, flush=True)
        elif nt % 20 == 0:
            print('..', L, 'vars', nv, 'mons', k, 'rank', r, 'incons', inc, '%.0fs' % (time.time()-t0), flush=True)
    if L > hi: break
print('done', nt, 'times %.0fs' % (time.time()-t0))
