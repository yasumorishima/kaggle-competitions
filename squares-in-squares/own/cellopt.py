"""Own periodic boundary-cell optimizer (axis staircase | 45-degree region).

Question: in the 45-degree band family the axis staircase meets the band
along the line x+y=const.  A straight interface wastes 1/2 per staircase step
(0.354 per unit length).  Can a periodic arrangement of the squares near the
interface waste less?

Cell.  Fixed axis squares (i+.5, j+.5) for i+j <= -1 (their outer corners lie
on x+y=1, the valleys on x+y=0).  The 45-degree region beyond is replaced by
the flat wall x+y <= c (rows of 45-degree squares are flush with such a line).
N free squares (x, y, angle) live in between and the whole picture is periodic
under T=(k,-k) (k staircase steps, length k*sqrt2).  Waste per period:

    W = k*(c-1) + k/2 - N           (straight interface: W = k/2)

and per unit length W/(k*sqrt2).  We minimise c for given (k, N) by a penalty
method: SAT penetration depth (+margin)^2 over all free-free pairs (with
periodic images, self-images included) and free-fixed pairs, plus
(corner_s - c)^2 for corners beyond the wall; objective c + mu*penalty with mu
continuation (L-BFGS), then a squeeze at fixed c to an exactly zero penalty.

Usage: python3 cellopt.py K N SECONDS SEED [H]   (H = initial strip height)
"""
import math
import sys
import time

import numpy as np
from numba import njit
from scipy.optimize import minimize

SQ2 = math.sqrt(2.0)
MARGIN = 1e-9


@njit(cache=True)
def _corners(x, y, t, px, py):
    c = math.cos(t)
    s = math.sin(t)
    ak = (1.0, -1.0, -1.0, 1.0)
    bk = (1.0, 1.0, -1.0, -1.0)
    for k in range(4):
        px[k] = x + 0.5 * (ak[k] * c - bk[k] * s)
        py[k] = y + 0.5 * (ak[k] * s + bk[k] * c)


@njit(cache=True)
def pair_pen(xi, yi, ti, xj, yj, tj, margin, g):
    """SAT depth penalty for squares i, j.  g[0:3] += grad wrt i, g[3:6] wrt j."""
    pxi = np.empty(4)
    pyi = np.empty(4)
    pxj = np.empty(4)
    pyj = np.empty(4)
    _corners(xi, yi, ti, pxi, pyi)
    _corners(xj, yj, tj, pxj, pyj)
    best = 1e300
    bo = 0
    bA = 0
    bkA = 0
    bB = 0
    bkB = 0
    for a in range(4):
        th = ti if a < 2 else tj
        phi = th + (0.0 if a % 2 == 0 else 0.5 * math.pi)
        ux = math.cos(phi)
        uy = math.sin(phi)
        mxi = -1e300
        mni = 1e300
        mxj = -1e300
        mnj = 1e300
        kmxi = 0
        kmni = 0
        kmxj = 0
        kmnj = 0
        for k in range(4):
            p = ux * pxi[k] + uy * pyi[k]
            q = ux * pxj[k] + uy * pyj[k]
            if p > mxi:
                mxi = p
                kmxi = k
            if p < mni:
                mni = p
                kmni = k
            if q > mxj:
                mxj = q
                kmxj = k
            if q < mnj:
                mnj = q
                kmnj = k
        if mxi < mxj:
            A = mxi
            sA = 0
            kA = kmxi
        else:
            A = mxj
            sA = 1
            kA = kmxj
        if mni > mnj:
            B = mni
            sB = 0
            kB = kmni
        else:
            B = mnj
            sB = 1
            kB = kmnj
        o = A - B
        if o < best:
            best = o
            bo = a
            bA = sA
            bkA = kA
            bB = sB
            bkB = kB
    d = best + margin
    if d <= 0.0:
        return 0.0
    gd = 2.0 * d
    th = ti if bo < 2 else tj
    phi = th + (0.0 if bo % 2 == 0 else 0.5 * math.pi)
    ux = math.cos(phi)
    uy = math.sin(phi)
    vx = -uy
    vy = ux
    own = 0 if bo < 2 else 1
    for side in range(2):
        s = bA if side == 0 else bB
        k = bkA if side == 0 else bkB
        sg = 1.0 if side == 0 else -1.0
        if s == 0:
            X, Y, PX, PY = xi, yi, pxi[k], pyi[k]
        else:
            X, Y, PX, PY = xj, yj, pxj[k], pyj[k]
        o3 = 3 * s
        g[o3] += sg * gd * ux
        g[o3 + 1] += sg * gd * uy
        g[o3 + 2] += sg * gd * (ux * (-(PY - Y)) + uy * (PX - X))
        g[3 * own + 2] += sg * gd * (vx * PX + vy * PY)
    return d * d


@njit(cache=True)
def cell_energy(z, n, k, margin):
    """Penalty (no objective) at the c stored in z[3n]; returns (E, grad)."""
    c = z[3 * n]
    gz = np.zeros(z.shape[0])
    E = 0.0
    g6 = np.zeros(6)
    px = np.empty(4)
    py = np.empty(4)
    Tx = float(k)
    Ty = -float(k)
    for s in range(n):
        x = z[s]
        y = z[n + s]
        t = z[2 * n + s]
        _corners(x, y, t, px, py)
        for q in range(4):
            v = px[q] + py[q] - c
            if v > 0.0:
                E += v * v
                gg = 2.0 * v
                gz[s] += gg
                gz[n + s] += gg
                gz[2 * n + s] += gg * (-(py[q] - y) + (px[q] - x))
                gz[3 * n] -= gg
        # fixed axis squares i+j <= -1 near (x, y)
        i0 = int(math.floor(x)) - 2
        j0 = int(math.floor(y)) - 2
        for i in range(i0, i0 + 5):
            for j in range(j0, j0 + 5):
                if i + j > -1:
                    continue
                fx = i + 0.5
                fy = j + 0.5
                if (fx - x) ** 2 + (fy - y) ** 2 >= 2.0:
                    continue
                g6[:] = 0.0
                e = pair_pen(x, y, t, fx, fy, 0.0, margin, g6)
                if e > 0.0:
                    E += e
                    gz[s] += g6[0]
                    gz[n + s] += g6[1]
                    gz[2 * n + s] += g6[2]
    for a in range(n):
        for b in range(a, n):
            for m in range(-2, 3):
                if a == b and m <= 0:
                    continue
                xb = z[b] + m * Tx
                yb = z[n + b] + m * Ty
                dx = z[a] - xb
                dy = z[n + a] - yb
                if dx * dx + dy * dy >= 2.0:
                    continue
                g6[:] = 0.0
                e = pair_pen(z[a], z[n + a], z[2 * n + a], xb, yb, z[2 * n + b], margin, g6)
                if e > 0.0:
                    E += e
                    gz[a] += g6[0]
                    gz[n + a] += g6[1]
                    gz[2 * n + a] += g6[2]
                    gz[b] += g6[3]
                    gz[n + b] += g6[4]
                    gz[2 * n + b] += g6[5]
    return E, gz


def obj(z, n, k, mu):
    E, g = cell_energy(z, n, k, MARGIN)
    g = mu * g
    g[3 * n] += 1.0
    return z[3 * n] + mu * E, g


def fixed_c(z, n, k):
    """Relax at fixed c (gradient wrt c zeroed)."""
    def f(w):
        zz = np.concatenate([w, [z[3 * n]]])
        E, g = cell_energy(zz, n, k, MARGIN)
        return E, g[:3 * n]
    res = minimize(f, z[:3 * n], jac=True, method='L-BFGS-B',
                   options={'maxiter': 1500, 'ftol': 0.0, 'gtol': 0.0, 'maxcor': 30})
    return np.concatenate([res.x, [z[3 * n]]]), res.fun


def solve(z, n, k):
    for mu in (1e1, 1e3, 1e5, 1e7):
        res = minimize(obj, z, args=(n, k, mu), jac=True, method='L-BFGS-B',
                       options={'maxiter': 1500, 'ftol': 1e-15, 'gtol': 1e-12, 'maxcor': 30})
        z = res.x
    # squeeze: smallest c with zero penalty, starting slightly above
    c = z[3 * n]
    hi = None
    for d in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2):
        zz = z.copy()
        zz[3 * n] = c + d
        zz, E = fixed_c(zz, n, k)
        if E == 0.0:
            hi = zz
            break
    if hi is None:
        return None
    lo_c = c
    for _ in range(9):
        mid = 0.5 * (lo_c + hi[3 * n])
        zz = hi.copy()
        zz[3 * n] = mid
        zz, E = fixed_c(zz, n, k)
        if E == 0.0:
            hi = zz
        else:
            lo_c = mid
    return hi


def waste(c, k, n):
    return k * (c - 1) + 0.5 * k - n


def random_start(n, k, H, rng, mode):
    """mode 0: random; 1: staircase layers + rest random near wall;
    2: staircase layers + 45-degree squares near the wall."""
    if mode == 3:
        return layered_start(n, k, rng)
    u = rng.uniform(0, k * SQ2, n)
    s = rng.uniform(0.3, H, n)
    t = rng.uniform(0, math.pi / 2, n)
    if mode >= 1:
        L = n // k
        L = rng.integers(max(0, L - 2), L + 1)
        m = 0
        for h in range(L):
            for q in range(k):
                if m >= n:
                    break
                # axis square (i, j) with i + j = h, i = q
                x, y = q + 0.5, h - q + 0.5
                s[m] = (x + y) / SQ2 * SQ2  # store s=x+y directly below
                u[m] = (x - y) / SQ2
                t[m] = 0.0
                m += 1
        top = L + 1.0
        for q in range(m, n):
            s[q] = top + rng.uniform(0.2, 1.5)
            t[q] = math.pi / 4 if mode == 2 else rng.uniform(0, math.pi / 2)
        s_is_xy = np.zeros(n, bool)
        s_is_xy[:m] = True
    else:
        s_is_xy = np.zeros(n, bool)
    # convert (u, s) -> (x, y);  s is x+y, u is (x-y)/sqrt2
    x = np.empty(n)
    y = np.empty(n)
    for q in range(n):
        ss = s[q]
        d = u[q] * SQ2
        x[q] = (ss + d) / 2
        y[q] = (ss - d) / 2
    jitter = 0.0 if mode == 0 else rng.uniform(0.0, 0.15)
    x += rng.normal(0, jitter, n)
    y += rng.normal(0, jitter, n)
    t += rng.normal(0, jitter, n)
    c0 = max(s.max() + 1.0, 1.0)
    return np.concatenate([x, y, t, [c0]])


def layered_start(n, k, rng):
    """h full staircase layers, then 45-degree rows (floor(k*sqrt2) squares
    each, evenly spaced along the period), then perturbation."""
    m45 = int(math.floor(k * SQ2 + 1e-9))
    h = n // k
    best = None
    for hh in range(h, -1, -1):
        rest = n - hh * k
        if rest % m45 == 0 or hh == 0:
            best = hh
            break
    hh = best if best is not None else h
    if rng.random() < 0.5:
        hh = max(0, hh - int(rng.integers(0, 2)))
    X, Y, T = [], [], []
    for h in range(hh):
        for q in range(k):
            X.append(q + 0.5)
            Y.append(h - q + 0.5)
            T.append(0.0)
    rest = n - len(X)
    row = 0
    off = rng.uniform(0, 1)
    while rest > 0:
        cnt = min(rest, m45)
        w = (1 + hh + row * SQ2 + SQ2 / 2)  # s = x+y of row centre line
        gap = (k * SQ2 - cnt) / cnt
        for q in range(cnt):
            u = off + q * (1 + gap)
            d = u * SQ2
            X.append((w + d) / 2)
            Y.append((w - d) / 2)
            T.append(math.pi / 4)
        rest -= cnt
        row += 1
    x = np.array(X) + rng.normal(0, rng.uniform(0, 0.12), n)
    y = np.array(Y) + rng.normal(0, rng.uniform(0, 0.12), n)
    t = np.array(T) + rng.normal(0, rng.uniform(0, 0.12), n)
    c0 = 1 + hh + row * SQ2 + 0.5
    return np.concatenate([x, y, t, [c0]])


def main():
    k = int(sys.argv[1])
    n = int(sys.argv[2])
    sec = float(sys.argv[3])
    seed = int(sys.argv[4])
    H = float(sys.argv[5]) if len(sys.argv) > 5 else n / k + 1.5
    rng = np.random.default_rng(seed)
    t0 = time.time()
    best = None
    it = 0
    while time.time() - t0 < sec:
        mode = (0, 1, 2, 3, 3, 3)[it % 6]
        it += 1
        z = random_start(n, k, H, rng, mode)
        try:
            z = solve(z, n, k)
        except Exception:
            continue
        if z is None:
            continue
        c = z[3 * n]
        w = waste(c, k, n)
        if best is None or w < best[0] - 1e-9:
            best = (w, z)
            print(f'it={it} mode={mode} c={c:.6f} waste/period={w:.5f} per_len={w / (k * SQ2):.5f}',
                  flush=True)
            np.save(f'cell_k{k}_n{n}_s{seed}.npy', z)
    print('done', it, None if best is None else best[0] / (k * SQ2))


if __name__ == '__main__':
    main()
