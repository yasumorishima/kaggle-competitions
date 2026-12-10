"""Given snapshot st and qubit q with support S: observed truth table (with don't-cares) and the lowest GF(2) degree d such
that some polynomial of degree <= d over S fits all observed points; returns the fitted ANF (own code, 12-09)."""
import itertools, numpy as np

def table(st, q, S):
    idx = np.zeros(st.shape[1], np.int64)
    for j, k in enumerate(S): idx |= st[k].astype(np.int64) << j
    tab = {}
    for i, v in zip(*np.unique(np.stack([idx, st[q].astype(np.int64)]), axis=1)): tab.setdefault(int(i), set()).add(int(v))
    assert all(len(v) == 1 for v in tab.values())
    return {i: v.pop() for i, v in tab.items()}

def gf2solve(M, y):
    """M rows = equations (uint8 0/1), solve M c = y; return c or None."""
    M = np.concatenate([M, y[:, None]], axis=1).astype(np.uint8); r = 0; piv = []
    nc = M.shape[1] - 1
    for c in range(nc):
        nz = np.flatnonzero(M[r:, c])
        if not len(nz): continue
        p = r + nz[0]; M[[r, p]] = M[[p, r]]
        rows = np.flatnonzero(M[:, c]); rows = rows[rows != r]; M[rows] ^= M[r]; piv.append(c); r += 1
        if r == M.shape[0]: break
    if M[r:, -1].any(): return None
    sol = np.zeros(nc, np.uint8)
    for i, c in enumerate(piv): sol[c] = M[i, -1]
    return sol

def fit(tab, n, dmax=None):
    pts = np.array(sorted(tab)); y = np.array([tab[p] for p in pts], np.uint8)
    for d in range(0, (dmax or n) + 1):
        mons = [m for k in range(d + 1) for m in itertools.combinations(range(n), k)]
        M = np.array([[all((p >> v) & 1 for v in m) for m in mons] for p in pts], np.uint8)
        sol = gf2solve(M, y)
        if sol is not None: return d, [m for m, s in zip(mons, sol) if s]
    return None, None
