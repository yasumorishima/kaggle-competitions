"""Upper bound on the multiplicative complexity (AND count) of a Boolean function with don't-cares (own code, 12-09):
affine -> 0; quadratic -> half the rank of its alternating form; else Davio split f = h + x*g on the best variable
(h fitted on the x=0 points, g on the x=1 points given h), recursively. Lower bound: (min fitting degree) - 1."""
import itertools, functools, numpy as np
import inv_fanf as A

def gf2rank(M):
    M = M.copy() % 2; r = 0
    for c in range(M.shape[1]):
        nz = np.flatnonzero(M[r:, c])
        if not len(nz): continue
        p = r + nz[0]; M[[r, p]] = M[[p, r]]
        rows = np.flatnonzero(M[:, c]); rows = rows[rows != r]; M[rows] ^= M[r]; r += 1
        if r == M.shape[0]: break
    return r

def fitdeg(tab, n, d):
    pts = np.array(sorted(tab), np.int64); y = np.array([tab[p] for p in pts], np.uint8)
    mons = [m for k in range(d + 1) for m in itertools.combinations(range(n), k)]
    M = np.array([[all((p >> v) & 1 for v in m) for m in mons] for p in pts], np.uint8).reshape(len(pts), len(mons))
    sol = A.gf2solve(M, y)
    return None if sol is None else [m for m, s in zip(mons, sol) if s]

def evalpoly(poly, n):
    xs = np.arange(1 << n)
    out = np.zeros(1 << n, np.uint8)
    for m in poly:
        v = np.ones(1 << n, np.uint8)
        for i in m: v &= ((xs >> i) & 1).astype(np.uint8)
        out ^= v
    return out

def ub(tab, n, depth=0):
    """tab: {point: bit} over n vars; returns (cost, full truth table over 2^n)."""
    return _ub(tuple(sorted(tab.items())), n)

@functools.lru_cache(maxsize=None)
def _ub(items, n):
    tab = dict(items)
    if not tab: return 0, np.zeros(1 << n, np.uint8)
    p1 = fitdeg(tab, n, 1)
    if p1 is not None: return 0, evalpoly(p1, n)
    p2 = fitdeg(tab, n, 2)
    if p2 is not None:
        B = np.zeros((n, n), np.uint8)
        for m in p2:
            if len(m) == 2: B[m[0], m[1]] = B[m[1], m[0]] = 1
        return gf2rank(B) // 2, evalpoly(p2, n)
    best = None
    for x in range(n):
        rest = [i for i in range(n) if i != x]
        def sub(p): return sum(((p >> v) & 1) << j for j, v in enumerate(rest))
        t0 = {sub(p): b for p, b in tab.items() if not (p >> x) & 1}
        t1 = {sub(p): b for p, b in tab.items() if (p >> x) & 1}
        c0, H = _ub(tuple(sorted(t0.items())), n - 1)
        c1, G = _ub(tuple(sorted({p: b ^ int(H[p]) for p, b in t1.items()}.items())), n - 1)
        c = c0 + c1 + 1
        if best is None or c < best[0]:
            full = np.zeros(1 << n, np.uint8)
            for p in range(1 << n):
                s = sub(p); full[p] = H[s] ^ (G[s] if (p >> x) & 1 else 0)
            best = (c, full)
    return best

def lb(tab, n):
    d, _ = A.fit(tab, n, 8)
    return None if d is None else max(d - 1, 0)
