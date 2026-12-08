# For conditional CCZ fixups in invsqrt: is the phase a&b&c (on the fix branch) a quadratic function of live qubits at some later time
# (before the condition bit is overwritten)? If so, the CCZ could become CZ/Z (Clifford) there.
import sys, numpy as np, itertools
sys.path.insert(0, sys.argv[1]); import trace as T
kmx = sys.argv[2]; targets = [int(x) for x in sys.argv[3].split(',')]; step = int(sys.argv[4]); NS = int(sys.argv[5])
lines = open(kmx).read().split('\n'); lnum = []
for i, ln in enumerate(lines, 1):
    t = ln.split()
    if not t or t[0] in ('APPEND_TO_REGISTER','REGISTER'): continue
    lnum.append(i)
ops = T.parse(kmx)
rng = np.random.default_rng(5)
xs = np.unique(np.concatenate([np.arange(1, 1025), rng.integers(1, T.MAXX+1, 12000)])).astype(np.int64); n = len(xs)
tr = T.Tracer(xs, 36, 3000, rng)
bits = lambda v: np.unpackbits(v.view(np.uint8), bitorder='little')[:n]
def quadfit(A, g, sel):
    V = [i for i in range(36) if 0 < A[i][sel].mean() < 1]
    mons = [()] + [(i,) for i in V] + list(itertools.combinations(V, 2))
    M = np.empty((len(sel), len(mons)+1), np.uint8)
    for j, m in enumerate(mons):
        v = np.ones(len(sel), np.uint8)
        for i in m: v &= A[i][sel]
        M[:, j] = v
    M[:, -1] = g[sel]
    Aug = np.packbits(M, axis=1, bitorder='little'); k = len(mons); r = 0
    gb = lambda R, c: (R[:, c >> 3] >> (c & 7)) & 1
    for c in range(k):
        nz = np.flatnonzero(gb(Aug[r:], c))
        if not len(nz): continue
        p = r + nz[0]; Aug[[r, p]] = Aug[[p, r]]
        h = np.flatnonzero(gb(Aug, c)); h = h[h != r]; Aug[h] ^= Aug[r]; r += 1
        if r == len(sel): break
    return int(gb(Aug, k)[r:].sum())
active = {}  # line -> (g, sel, bit)
for j, (op, a, c) in enumerate(ops):
    L = lnum[j]
    if L in targets:
        m = bits(tr.mask(c)) == 1
        q1, q2, q3 = (int(s[1:]) for s in a)
        g = bits(tr.q[q1] & tr.q[q2] & tr.q[q3])
        sel = np.flatnonzero(m); sel = sel[np.random.default_rng(0).permutation(len(sel))[:NS]]
        active[L] = (g, sel, c, None)
        print('start', L, ' '.join([op]+a), 'if b%s' % c, 'branch frac %.3f' % m.mean(), 'g mean %.3f' % g[m].mean(), flush=True)
    # condition bit overwritten -> stop tracking
    if op == 'HMR':
        bb = int(a[1][1:])
        for k2 in list(active):
            if active[k2][2] == bb: print('stop', k2, 'bit overwritten at line', L, flush=True); del active[k2]
    if active and j % step == 0:
        A = np.array([bits(tr.q[i]) for i in range(36)], np.uint8)
        for k2, (g, sel, cb, _) in active.items():
            if k2 == L: continue
            inc = quadfit(A, g, sel)
            if inc == 0: print('QUAD FIT', k2, 'at line', L, flush=True)
    tr.step(op, a, c)
print('done')
