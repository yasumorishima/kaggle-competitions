"""Pebbling test (own analysis, invsqrt): for an idle window (a,b) of qubit q, is q at the window ends a function of the other live qubits (amb = share of x where it is not), and is it affine / quadratic / cubic in them?
usage: inv_pebble.py circuit.kmx q:a:b ...  (all 3,133,452 x; about 10 s per window)"""
import sys, numpy as np, itertools
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from trace import parse, Tracer
ops = parse(sys.argv[1]); jobs = [tuple(int(v) for v in s.split(':')) for s in sys.argv[2:]]
nq = 1 + max(int(a[1:]) for o, A, c in ops for a in A if a.startswith('q'))
nb = 1 + max([int(a[1:]) for o, A, c in ops for a in A if a.startswith('b')] + [c for o, A, c in ops if c is not None] + [0])
xs = np.arange(1, 3133452 + 1, dtype=np.int64)
tr = Tracer(xs, nq, nb, np.random.default_rng(7))
want = {}
for q, a, b in jobs: want.setdefault(a + 1, []).append((q, 'start')); want.setdefault(b, []).append((q, 'end'))
def solve(F, y):
    """GF(2) least: is y in span of rows of F (features x lanes)? returns bool via elimination on augmented."""
    M = np.vstack([F, y[None]]).astype(np.uint8)
    Mt = np.packbits(M, axis=1)   # rows packed
    rows = [int.from_bytes(r.tobytes(), 'big') for r in Mt]
    basis = {}
    for r in rows[:-1]:
        while r:
            h = r.bit_length() - 1
            if h in basis: r ^= basis[h]
            else: basis[h] = r; break
    r = rows[-1]
    while r:
        h = r.bit_length() - 1
        if h in basis: r ^= basis[h]
        else: return False
    return True
rng = np.random.default_rng(0)
for i, (op, A, c) in enumerate(ops):
    if i in want:
        st = np.unpackbits(tr.q.view(np.uint8), axis=1, bitorder='little')[:, :tr.n].astype(bool)
        live = [k for k in range(nq) if st[k].any()]
        for q, tag in want[i]:
            oth = [k for k in live if k != q]
            key = np.packbits(st[oth].T, axis=1); kv = np.ascontiguousarray(key).view(np.dtype((np.void, key.shape[1]))).ravel()
            u, inv = np.unique(kv, return_inverse=True); ones = np.bincount(inv, weights=st[q]); tot = np.bincount(inv)
            amb = ((ones > 0) & (ones < tot))[inv].mean()
            sub = rng.choice(tr.n, 3000, replace=False)
            O = st[oth][:, sub]
            aff = solve(np.vstack([O, np.ones(len(sub), bool)]), st[q][sub])
            quad = None
            if not aff and amb == 0:
                sub2 = rng.choice(tr.n, 4000, replace=False); O2 = st[oth][:, sub2]
                P = [O2[x] & O2[y] for x, y in itertools.combinations(range(len(oth)), 2)]
                quad = solve(np.vstack([O2, np.ones(len(sub2), bool)] + [np.array(P)]), st[q][sub2])
                if not quad:
                    sub3 = rng.choice(tr.n, 9000, replace=False); O3 = st[oth][:, sub3]
                    P2 = [O3[x] & O3[y] for x, y in itertools.combinations(range(len(oth)), 2)]
                    P3 = [O3[x] & O3[y] & O3[z] for x, y, z in itertools.combinations(range(len(oth)), 3)]
                    quad = 'cubic=' + str(solve(np.vstack([O3, np.ones(len(sub3), bool), np.array(P2), np.array(P3)]), st[q][sub3]))
            print(f'q{q} {tag} t={i} live={len(live)} amb={amb:.5f} affine={aff} quadratic={quad}', flush=True)
    tr.step(op, A, c)
