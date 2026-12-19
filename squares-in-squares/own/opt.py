"""Own local optimizer for small n (separating-line formulation + SLSQP).

Variables: centre/angle of every square, the side L, and for every nearby pair
a separating line (angle phi, offset b).  Constraints: the 4 corners of square
i lie on one side of the line, the 4 corners of square j on the other, all
corners inside [0, L]^2.  Objective: minimise L.  The optimiser only ever
sees smooth constraints; the result is re-checked by our own SAT checker (and
by the build step after scaling by 1+GAP), so a solver tolerance can never
leak into the submission.

Usage: python3 opt.py OUT_DIR NMIN NMAX [unused] [base_seconds] [step]
Writes OUT_DIR/n{n}.json = {"L":..., "squares": [[x,y,a],...]} when it beats
the current table value.
"""
import json
import math
import os
import random
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import check  # noqa: E402

AK = np.array([1, -1, -1, 1], float)
BK = np.array([1, 1, -1, -1], float)


def corners_of(x, y, t):
    c, s = np.cos(t)[:, None], np.sin(t)[:, None]
    X = x[:, None] + 0.5 * (AK * c - BK * s)
    Y = y[:, None] + 0.5 * (AK * s + BK * c)
    dX = 0.5 * (-AK * s - BK * c)
    dY = 0.5 * (AK * c - BK * s)
    return X, Y, dX, dY


def pick_pairs(x, y, rad=2.2):
    n = len(x)
    P = []
    for i in range(n):
        for j in range(i + 1, n):
            if (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 < rad * rad:
                P.append((i, j))
    return np.array(P, int).reshape(-1, 2)


def init_lines(x, y, t, P):
    X, Y, _, _ = corners_of(x, y, t)
    phis, bs = [], []
    for i, j in P:
        best = None
        for a in (t[i], t[i] + math.pi / 2, t[j], t[j] + math.pi / 2,
                  math.atan2(y[j] - y[i], x[j] - x[i])):
            for sgn in (0, math.pi):
                u = (math.cos(a + sgn), math.sin(a + sgn))
                pi = u[0] * X[i] + u[1] * Y[i]
                pj = u[0] * X[j] + u[1] * Y[j]
                gap = pj.min() - pi.max()
                if best is None or gap > best[0]:
                    best = (gap, a + sgn, (pj.min() + pi.max()) / 2)
        phis.append(best[1])
        bs.append(best[2])
    return np.array(phis), np.array(bs)


def solve(x, y, t, L0, maxiter=300):
    n = len(x)
    P = pick_pairs(x, y)
    phi, b = init_lines(x, y, t, P)
    m = len(P)
    nv = 3 * n + 1 + 2 * m
    iL = 3 * n
    z0 = np.concatenate([x, y, t, [L0], phi, b])
    I, J = (P[:, 0], P[:, 1]) if m else (np.zeros(0, int), np.zeros(0, int))

    def unpack(z):
        return z[:n], z[n:2 * n], z[2 * n:3 * n], z[iL], z[iL + 1:iL + 1 + m], z[iL + 1 + m:]

    def cons(z):
        xx, yy, tt, L, ph, bb = unpack(z)
        X, Y, _, _ = corners_of(xx, yy, tt)
        out = [X.ravel(), Y.ravel(), (L - X).ravel(), (L - Y).ravel()]
        if m:
            cu, su = np.cos(ph)[:, None], np.sin(ph)[:, None]
            out.append((bb[:, None] - (cu * X[I] + su * Y[I])).ravel())
            out.append(((cu * X[J] + su * Y[J]) - bb[:, None]).ravel())
        return np.concatenate(out)

    def jac(z):
        xx, yy, tt, L, ph, bb = unpack(z)
        X, Y, dX, dY = corners_of(xx, yy, tt)
        rows = []
        # containment: 4 blocks of 4n
        for sgn, which in ((1, 'x'), (1, 'y'), (-1, 'x'), (-1, 'y')):
            Jb = np.zeros((4 * n, nv))
            r = np.arange(4 * n)
            sq = r // 4
            k = r % 4
            if which == 'x':
                Jb[r, sq] = sgn
                Jb[r, 2 * n + sq] = sgn * dX[sq, k]
            else:
                Jb[r, n + sq] = sgn
                Jb[r, 2 * n + sq] = sgn * dY[sq, k]
            if sgn < 0:
                Jb[r, iL] = 1
            rows.append(Jb)
        if m:
            cu, su = np.cos(ph), np.sin(ph)
            for side, S in ((-1, I), (1, J)):
                Jb = np.zeros((4 * m, nv))
                r = np.arange(4 * m)
                p = r // 4
                k = r % 4
                sq = S[p]
                Jb[r, sq] = side * cu[p]
                Jb[r, n + sq] = side * su[p]
                Jb[r, 2 * n + sq] = side * (cu[p] * dX[sq, k] + su[p] * dY[sq, k])
                Jb[r, iL + 1 + p] = side * (-su[p] * X[sq, k] + cu[p] * Y[sq, k])
                Jb[r, iL + 1 + m + p] = -side
                rows.append(Jb)
        return np.vstack(rows)

    def f(z):
        return z[iL]

    def g(z):
        e = np.zeros(nv)
        e[iL] = 1
        return e

    res = minimize(f, z0, jac=g, method='SLSQP',
                   constraints=[{'type': 'ineq', 'fun': cons, 'jac': jac}],
                   options={'maxiter': maxiter, 'ftol': 1e-14})
    xx, yy, tt, L, _, _ = unpack(res.x)
    return xx, yy, tt


def certify(x, y, t):
    """Return (L_after_scaling, squares) if our checker accepts after build's scaling."""
    lam = 1 + build.GAP
    ok, L, mg, bad = check.check_puzzle(lam * x, lam * y, t)
    if not ok:
        return None
    # translate to the box origin
    cs = check.corners(x, y, t)
    x0, y0 = cs[:, :, 0].min(), cs[:, :, 1].min()
    sq = [[float(a - x0), float(b - y0), float(c)] for a, b, c in zip(x, y, t)]
    Lb = max(cs[:, :, 0].max() - x0, cs[:, :, 1].max() - y0)
    return float(Lb), sq


def run_n(n, best, out_dir, restarts, budget, rng):
    """Multistart: random starts in a box slightly larger than the current L,
    plus perturbations of the current packing; keep the best certified one."""
    L_cur, sqs = build.build_recipe(n, best[n][1], best)
    base = np.array(sqs[:n], float)
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    t0 = time.time()
    found = None
    tries = 0
    while time.time() - t0 < budget:
        tries += 1
        if tries % 4 == 0:
            S = base.copy()
            amp = nrng.uniform(0.05, 0.4)
            S += nrng.uniform(-amp, amp, S.shape)
            x, y, t = S[:, 0], S[:, 1], S[:, 2]
            L0 = check.side_length(x, y, t)
        else:
            L0 = L_cur + nrng.uniform(0.0, 0.4)
            x = nrng.uniform(0.5, L0 - 0.5, n)
            y = nrng.uniform(0.5, L0 - 0.5, n)
            t = nrng.uniform(0, math.pi / 2, n)
        c = None
        try:
            for _ in range(3):
                x, y, t = solve(x, y, t, L0, maxiter=500)
                c = certify(x, y, t)
                if c is not None:
                    break
                L0 = check.side_length(x, y, t)
        except Exception:
            continue
        if c is None:
            continue
        Lb, sq = c
        if Lb < L_cur - 1e-9 and (found is None or Lb < found[0]):
            found = (Lb, sq)
    if found:
        with open(os.path.join(out_dir, f'n{n}.json'), 'w') as fh:
            json.dump({'L': found[0], 'squares': found[1]}, fh)
    return L_cur, (found[0] if found else None), tries


def main():
    out_dir = sys.argv[1]
    nmin, nmax = int(sys.argv[2]), int(sys.argv[3])
    restarts = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    budget = float(sys.argv[5]) if len(sys.argv) > 5 else 60
    os.makedirs(out_dir, exist_ok=True)
    best, _ = build.make_table(out_dir)
    rng = random.Random(12345)
    step = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    for n in range(nmin, nmax + 1, step):
        if math.isqrt(n) ** 2 == n:
            continue
        b = budget * (1 + n / 30)
        Lc, Lf, tries = run_n(n, best, out_dir, restarts, b, rng)
        print(n, round(Lc, 6), None if Lf is None else round(Lf, 6), tries, flush=True)


if __name__ == '__main__':
    main()
