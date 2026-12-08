# verify: CCZ at line Lc (cond bit) phase g=a&b&c on branch == quadratic form of live qubits at line Lt (all samples); print the form
import sys, numpy as np, itertools
sys.path.insert(0, sys.argv[1]); import trace as T
kmx = sys.argv[2]; Lc = int(sys.argv[3]); Lts = [int(x) for x in sys.argv[4].split(',')]; nr = int(sys.argv[5])
lines = open(kmx).read().split('\n'); lnum = []
for i, ln in enumerate(lines, 1):
    t = ln.split()
    if not t or t[0] in ('APPEND_TO_REGISTER','REGISTER'): continue
    lnum.append(i)
ops = T.parse(kmx)
rng = np.random.default_rng(11)
xs = np.unique(np.concatenate([np.arange(1, 8193), rng.integers(1, T.MAXX+1, nr)])).astype(np.int64); n = len(xs)
tr = T.Tracer(xs, 36, 3000, rng)
bits = lambda v: np.unpackbits(v.view(np.uint8), bitorder='little')[:n]
g = None
for j, (op, a, c) in enumerate(ops):
    L = lnum[j]
    if L == Lc:
        m = bits(tr.mask(c)) == 1; q1, q2, q3 = (int(s[1:]) for s in a)
        g = bits(tr.q[q1] & tr.q[q2] & tr.q[q3]); sel = np.flatnonzero(m)
        print('branch', len(sel), 'g ones on branch', int(g[sel].sum()))
    if L in Lts and g is not None:
        A = np.array([bits(tr.q[i]) for i in range(36)], np.uint8)
        V = [i for i in range(36) if 0 < A[i][sel].mean() < 1]
        mons = [()] + [(i,) for i in V] + list(itertools.combinations(V, 2))
        M = np.empty((len(sel), len(mons)), np.uint8)
        for k, mm in enumerate(mons):
            v = np.ones(len(sel), np.uint8)
            for i in mm: v &= A[i][sel]
            M[:, k] = v
        # least squares over GF(2) via elimination
        Aug = np.packbits(np.concatenate([M, g[sel][:, None]], 1), axis=1, bitorder='little'); K = len(mons); r = 0; piv = []
        gb = lambda R, cc: (R[:, cc >> 3] >> (cc & 7)) & 1
        for cc in range(K):
            nz = np.flatnonzero(gb(Aug[r:], cc))
            if not len(nz): continue
            p = r + nz[0]; Aug[[r, p]] = Aug[[p, r]]
            h = np.flatnonzero(gb(Aug, cc)); h = h[h != r]; Aug[h] ^= Aug[r]; piv.append(cc); r += 1
        rhs = gb(Aug, K); inc = int(rhs[r:].sum())
        print('line', L, ' '.join([op]+a), 'vars', len(V), 'rank', r, 'inconsistent', inc)
        if inc == 0:
            co = np.zeros(K, np.uint8)
            for i, pc in enumerate(piv): co[pc] = rhs[i]
            print('  form:', [mons[i] for i in range(K) if co[i]])
    tr.step(op, a, c)
