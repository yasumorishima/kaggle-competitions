"""Insert-and-relax for large n (own code, 2026-12-19).

Start from one of our own packings with c squares in a box of side L.  Find
holes (grid points far from every square), drop one extra square there and
relax only a local window around it with fastopt.energy_grad (the window's
outer ring is held fixed through L-BFGS-B bounds, the box side is fixed at
L_t).  When the overlap energy reaches zero the whole packing (c+1 squares)
is certified by check.py after build's 1+GAP scaling.  Repeating gives c+2,
... at the same side, i.e. new upper bounds L(c+1) <= L_t.

Usage (library): improve(S, L_t, tries, rng) -> list of certified packings
"""
import os as _os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    _os.environ.setdefault(_v, '1')
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check  # noqa: E402
import fastopt  # noqa: E402

MARGIN = 2e-9


def holes(S, L, k=12, step=0.125):
    """Grid points with the largest clearance (distance to the nearest
    square center), at least 1.2 apart."""
    g = np.arange(0.5, L - 0.5 + 1e-9, step)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    # nearest center distance via bucketing
    from scipy.spatial import cKDTree
    d, _ = cKDTree(S[:, :2]).query(P)
    order = np.argsort(-d)
    out = []
    for i in order:
        if d[i] < 0.62:
            break
        p = P[i]
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 1.44 for q in out):
            out.append(p)
        if len(out) >= k:
            break
    return out


def local_relax(S, L, p, ang, rfree=2.6, rring=4.0, maxiter=4000):
    """Add a square at p with angle ang; relax the squares within rfree of p
    (the ring up to rring is fixed).  Returns (S_new, energy)."""
    d2 = ((S[:, :2] - p) ** 2).sum(1)
    free = np.where(d2 < rfree * rfree)[0]
    ring = np.where((d2 >= rfree * rfree) & (d2 < rring * rring))[0]
    loc = np.concatenate([free, ring])
    T = np.vstack([S[loc], [[p[0], p[1], ang]]])
    m = len(T)
    nf = len(free)
    z0 = np.concatenate([T[:, 0], T[:, 1], T[:, 2]])
    bnds = []
    for c in range(3):
        for i in range(m):
            if nf <= i < m - 1:   # ring: fixed
                bnds.append((z0[c * m + i], z0[c * m + i]))
            else:
                bnds.append((None, None))
    best = None
    for mt in (maxiter,):
        res = minimize(fastopt.energy_grad, z0, args=(m, L, MARGIN), jac=True, method='L-BFGS-B',
                       bounds=bnds, options={'maxiter': mt, 'ftol': 0.0, 'gtol': 0.0, 'maxcor': 30})
        best = res
    z = best.x
    T2 = np.stack([z[:m], z[m:2 * m], z[2 * m:]], 1)
    out = S.copy()
    out[free] = T2[:nf]
    out = np.vstack([out, T2[-1:]])
    return out, best.fun


def certify(S, L_t):
    lam = 1 + 3e-8
    ok, L, mg, bad = check.check_puzzle(lam * S[:, 0], lam * S[:, 1], S[:, 2])
    if not ok:
        return None
    cs = check.corners(S[:, 0], S[:, 1], S[:, 2])
    x0, y0 = cs[:, :, 0].min(), cs[:, :, 1].min()
    T = S.copy()
    T[:, 0] -= x0
    T[:, 1] -= y0
    return float(L), T


def improve(S, L_t, rng, tries=40, depth=3, log=None):
    """Greedy chain: insert squares one by one at side L_t.  Returns a list of
    (count, L, squares) certified packings with more squares than S."""
    S = np.asarray(S, float)
    found = []
    for _ in range(depth):
        hs = holes(S, L_t)
        ok = False
        for t in range(tries):
            if not hs:
                break
            p = hs[t % len(hs)] + rng.normal(0, 0.15, 2)
            ang = rng.uniform(0, math.pi / 2)
            for rf in (2.2, 3.0):
                S2, e = local_relax(S, L_t, p, ang, rfree=rf, rring=rf + 1.5)
                if e < 1e-18:
                    c = certify(S2, L_t)
                    if c is not None:
                        found.append((len(S2), c[0], c[1]))
                        if log:
                            log(f'  +1 -> {len(S2)} at L={c[0]:.6f}')
                        S = S2
                        ok = True
                        break
            if ok:
                break
        if not ok:
            break
    return found
