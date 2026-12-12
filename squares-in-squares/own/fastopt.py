"""Own fast optimizer (numba penalty + L-BFGS) for small/medium n.

Energy at a fixed side L:
  sum over pairs of (penetration depth + MARGIN)^2 where positive (SAT depth:
  the smallest overlap of the two projections over the 4 square axes), plus
  squared wall violations of every corner.  The energy is exactly 0 only when
  every pair is separated by >= MARGIN on some axis and every corner is inside
  [0, L]^2, so a zero-energy point is feasible by construction; it is then
  re-checked by our own checker after build's 1+GAP scaling.

Search per n: start from our own packings (current best of n, best of n+1
minus one square, best of n-1 plus one square, random), squeeze L in steps,
keep the smallest certified L.  Results go to OUT_DIR/n{n}.json (only when
they beat the current table, including envelope/lift entries).

Usage: python3 fastopt.py OUT_DIR NMIN NMAX STEP OFFSET SECONDS_BASE        (penalty squeeze)
       python3 fastopt.py multi OUT_DIR NMIN NMAX STEP OFFSET SECONDS_BASE  (separating-line multistart, main)
"""
import os as _os
# single-threaded BLAS: the L-BFGS-B step (setulb) was 50x slower with
# threaded OpenBLAS on a shared machine (47.8 s -> 0.88 s per n=29 start)
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    _os.environ.setdefault(_v, '1')
import json
import math
import os
import sys
import time

import numpy as np
from numba import njit
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import check  # noqa: E402

MARGIN = 2e-9
PLUS_FRAC = float(os.environ.get('SQSQ_PLUS_FRAC', '0.0'))  # share of 'n-1 plus one' starts
RANDOM_FRAC = float(os.environ.get('SQSQ_RANDOM_FRAC', '0.55'))  # share of random starts in run_n2
AK = np.array([1.0, -1.0, -1.0, 1.0])
BK = np.array([1.0, 1.0, -1.0, -1.0])


@njit(cache=True)
def energy_grad(z, n, L, margin):
    x = z[:n]
    y = z[n:2 * n]
    t = z[2 * n:3 * n]
    g = np.zeros(3 * n)
    E = 0.0
    px = np.empty((n, 4))
    py = np.empty((n, 4))
    ak = np.array([1.0, -1.0, -1.0, 1.0])
    bk = np.array([1.0, 1.0, -1.0, -1.0])
    for s in range(n):
        c = math.cos(t[s])
        si = math.sin(t[s])
        for k in range(4):
            px[s, k] = x[s] + 0.5 * (ak[k] * c - bk[k] * si)
            py[s, k] = y[s] + 0.5 * (ak[k] * si + bk[k] * c)
    # walls
    for s in range(n):
        for k in range(4):
            for d in range(2):
                p = px[s, k] if d == 0 else py[s, k]
                v = 0.0
                sg = 0.0
                if p < 0.0:
                    v = -p
                    sg = -1.0
                elif p > L:
                    v = p - L
                    sg = 1.0
                if v > 0.0:
                    E += v * v
                    gp = 2.0 * v * sg
                    # dp/dc and dp/dtheta
                    if d == 0:
                        g[s] += gp
                        g[2 * n + s] += gp * (-(py[s, k] - y[s]))
                    else:
                        g[n + s] += gp
                        g[2 * n + s] += gp * (px[s, k] - x[s])
    # pairs
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx * dx + dy * dy >= 2.0:
                continue
            best = 1e300
            bo = -1
            bA = 0
            bkA = 0
            bB = 0
            bkB = 0
            for a in range(4):
                own = i if a < 2 else j
                phi = t[own] + (0.0 if a % 2 == 0 else 0.5 * math.pi)
                ux = math.cos(phi)
                uy = math.sin(phi)
                mxi = -1e300
                mni = 1e300
                kmxi = 0
                kmni = 0
                mxj = -1e300
                mnj = 1e300
                kmxj = 0
                kmnj = 0
                for k in range(4):
                    pi = ux * px[i, k] + uy * py[i, k]
                    pj = ux * px[j, k] + uy * py[j, k]
                    if pi > mxi:
                        mxi = pi
                        kmxi = k
                    if pi < mni:
                        mni = pi
                        kmni = k
                    if pj > mxj:
                        mxj = pj
                        kmxj = k
                    if pj < mnj:
                        mnj = pj
                        kmnj = k
                if mxi < mxj:
                    A = mxi
                    sA = i
                    kA = kmxi
                else:
                    A = mxj
                    sA = j
                    kA = kmxj
                if mni > mnj:
                    B = mni
                    sB = i
                    kB = kmni
                else:
                    B = mnj
                    sB = j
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
                continue
            E += d * d
            gd = 2.0 * d
            own = i if bo < 2 else j
            phi = t[own] + (0.0 if bo % 2 == 0 else 0.5 * math.pi)
            ux = math.cos(phi)
            uy = math.sin(phi)
            vx = -uy
            vy = ux
            # + u . pA
            s = bA
            k = bkA
            g[s] += gd * ux
            g[n + s] += gd * uy
            g[2 * n + s] += gd * (ux * (-(py[s, k] - y[s])) + uy * (px[s, k] - x[s]))
            g[2 * n + own] += gd * (vx * px[s, k] + vy * py[s, k])
            # - u . pB
            s = bB
            k = bkB
            g[s] -= gd * ux
            g[n + s] -= gd * uy
            g[2 * n + s] -= gd * (ux * (-(py[s, k] - y[s])) + uy * (px[s, k] - x[s]))
            g[2 * n + own] -= gd * (vx * px[s, k] + vy * py[s, k])
    return E, g


def relax(S, L, maxiter=3000):
    n = len(S)
    z0 = np.concatenate([S[:, 0], S[:, 1], S[:, 2]])
    res = minimize(energy_grad, z0, args=(n, L, MARGIN), jac=True, method='L-BFGS-B',
                   options={'maxiter': maxiter, 'ftol': 0.0, 'gtol': 0.0, 'maxcor': 30})
    z = res.x
    return np.stack([z[:n], z[n:2 * n], z[2 * n:]], axis=1), res.fun


def certified(S):
    lam = 1 + build.GAP
    ok, L, mg, bad = check.check_puzzle(lam * S[:, 0], lam * S[:, 1], S[:, 2])
    if not ok:
        return None
    cs = check.corners(S[:, 0], S[:, 1], S[:, 2])
    x0, y0 = cs[:, :, 0].min(), cs[:, :, 1].min()
    T = S.copy()
    T[:, 0] -= x0
    T[:, 1] -= y0
    return float(max(cs[:, :, 0].max() - x0, cs[:, :, 1].max() - y0)), T


def squeeze(S, L_start, rng, deadline, noise=0.02):
    """Shrink L from a feasible S as far as the basin allows."""
    best = (L_start, S)
    step = max(0.002, 0.01 * (L_start / 5))
    cur = S
    fails = 0
    while time.time() < deadline and step > 2e-6 and fails < 12:
        Lt = best[0] - step
        T = cur * np.array([Lt / best[0], Lt / best[0], 1.0])
        T = T + rng.normal(0, noise * step / 0.01 if noise else 0, T.shape) * np.array([1, 1, 0.5])
        R, E = relax(T, Lt)
        c = certified(R) if E == 0.0 else None
        if c is not None and c[0] < best[0]:
            best = c
            cur = c[1]
            step *= 1.5
            fails = 0
        else:
            step *= 0.5
            fails += 1
    return best


def run_n(n, best, out_dir, budget, rng):
    L_cur, sq = build.build_recipe(n, best[n][1], best)
    base = np.array(sq[:n], float)
    starts = [('cur', base)]
    if n + 1 <= build.NMAX:
        _, s1 = build.build_recipe(n + 1, best[n + 1][1], best)
        s1 = np.array(s1[:n + 1], float)
        for k in rng.permutation(n + 1)[:6]:
            starts.append(('minus', np.delete(s1, k, axis=0)))
    t0 = time.time()
    deadline = t0 + budget
    found = (L_cur, None)
    it = 0
    while time.time() < deadline:
        if it < len(starts):
            tag, S = starts[it]
            S = S.copy()
        else:
            tag = 'rand'
            L0 = found[0] * 1.03
            S = np.stack([rng.uniform(0.5, L0 - 0.5, n), rng.uniform(0.5, L0 - 0.5, n),
                          rng.uniform(0, math.pi / 2, n)], axis=1)
            if rng.random() < 0.5:
                # perturbed current best
                B = found[1] if found[1] is not None else base
                S = B + rng.normal(0, rng.uniform(0.05, 0.3), B.shape)
        it += 1
        Ls = check.side_length(S[:, 0], S[:, 1], S[:, 2])
        # first make it feasible at its own L (or slightly larger), then squeeze
        target = min(Ls, found[0] * 1.03)
        R, E = relax(S, target)
        c = certified(R) if E == 0.0 else None
        tries = 0
        while c is None and tries < 4:
            target *= 1.01
            R, E = relax(R, target)
            c = certified(R) if E == 0.0 else None
            tries += 1
        if c is None:
            continue
        sub_deadline = min(deadline, time.time() + budget / 4)
        Lb, T = squeeze(c[1], c[0], rng, sub_deadline)
        if Lb < found[0] - 1e-9:
            found = (Lb, T)
            starts.insert(it, ('again', T.copy()))
    if found[1] is not None:
        with open(os.path.join(out_dir, f'n{n}.json'), 'w') as fh:
            json.dump({'L': found[0], 'squares': found[1].tolist()}, fh)
    return L_cur, found[0] if found[1] is not None else None, it


def main():
    out_dir = sys.argv[1]
    nmin, nmax, step, off = (int(a) for a in sys.argv[2:6])
    base_sec = float(sys.argv[6])
    best, _ = build.make_table(out_dir, log=lambda *a: None)
    rng = np.random.default_rng(1000 + off)
    for n in range(nmin + off, nmax + 1, step):
        if math.isqrt(n) ** 2 == n:
            continue
        Lc, Lf, it = run_n(n, best, out_dir, base_sec * (1 + n / 50), rng)
        print(n, round(Lc, 6), None if Lf is None else round(Lf, 6), it, flush=True)


if __name__ == '__main__' and not (len(sys.argv) > 1 and sys.argv[1] == 'multi'):
    main()


# ---------------------------------------------------------------------------
# separating-line penalty with L as a variable (continuation in mu)
# ---------------------------------------------------------------------------

@njit(cache=True)
def sepline_fg(z, n, P, mu, margin):
    m = P.shape[0]
    iL = 3 * n
    g = np.zeros(z.shape[0])
    L = z[iL]
    f = L
    g[iL] = 1.0
    px = np.empty((n, 4))
    py = np.empty((n, 4))
    ak = np.array([1.0, -1.0, -1.0, 1.0])
    bk = np.array([1.0, 1.0, -1.0, -1.0])
    for s in range(n):
        c = math.cos(z[2 * n + s])
        si = math.sin(z[2 * n + s])
        for k in range(4):
            px[s, k] = z[s] + 0.5 * (ak[k] * c - bk[k] * si)
            py[s, k] = z[n + s] + 0.5 * (ak[k] * si + bk[k] * c)
    for s in range(n):
        for k in range(4):
            dxt = -(py[s, k] - z[n + s])
            dyt = px[s, k] - z[s]
            # x >= 0
            v = -px[s, k]
            if v > 0:
                f += mu * v * v
                gg = 2 * mu * v
                g[s] -= gg
                g[2 * n + s] -= gg * dxt
            v = px[s, k] - L
            if v > 0:
                f += mu * v * v
                gg = 2 * mu * v
                g[s] += gg
                g[2 * n + s] += gg * dxt
                g[iL] -= gg
            v = -py[s, k]
            if v > 0:
                f += mu * v * v
                gg = 2 * mu * v
                g[n + s] -= gg
                g[2 * n + s] -= gg * dyt
            v = py[s, k] - L
            if v > 0:
                f += mu * v * v
                gg = 2 * mu * v
                g[n + s] += gg
                g[2 * n + s] += gg * dyt
                g[iL] -= gg
    for q in range(m):
        i = P[q, 0]
        j = P[q, 1]
        ph = z[iL + 1 + q]
        b = z[iL + 1 + m + q]
        ux = math.cos(ph)
        uy = math.sin(ph)
        for side in range(2):
            s = i if side == 0 else j
            sg = 1.0 if side == 0 else -1.0
            for k in range(4):
                pr = ux * px[s, k] + uy * py[s, k]
                v = sg * (pr - b) + margin
                if v > 0:
                    f += mu * v * v
                    gg = 2 * mu * v * sg
                    g[s] += gg * ux
                    g[n + s] += gg * uy
                    g[2 * n + s] += gg * (ux * (-(py[s, k] - z[n + s])) + uy * (px[s, k] - z[s]))
                    g[iL + 1 + q] += gg * (-uy * px[s, k] + ux * py[s, k])
                    g[iL + 1 + m + q] -= gg
    return f, g


def near_pairs(S, rad=2.0):
    d = S[:, None, :2] - S[None, :, :2]
    D = (d ** 2).sum(-1)
    i, j = np.where(np.triu(D < rad * rad, 1))
    return np.stack([i, j], 1).astype(np.int64)


def init_lines_fast(S, P):
    import opt
    return opt.init_lines(S[:, 0], S[:, 1], S[:, 2], P)


def sepline_solve(S, L0, mus=(1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9), maxiter=3000,
                  abort_L=None):
    """abort_L: after mu >= 1e3, give up (return None) when L is above it."""
    n = len(S)
    P = near_pairs(S)
    phi, b = init_lines_fast(S, P)
    z = np.concatenate([S[:, 0], S[:, 1], S[:, 2], [L0], phi, b])
    for mu in mus:
        res = minimize(sepline_fg, z, args=(n, P, mu, 0.0), jac=True, method='L-BFGS-B',
                       options={'maxiter': maxiter, 'ftol': 1e-15, 'gtol': 1e-12, 'maxcor': 30})
        z = res.x
        if abort_L is not None and mu >= 1e3 and z[3 * n] > abort_L:
            return None
        S = np.stack([z[:n], z[n:2 * n], z[2 * n:3 * n]], 1)
        P2 = near_pairs(S)
        if len(P2) != len(P) or (len(P2) and not np.array_equal(P2, P)):
            # re-pair, keep lines of surviving pairs
            old = {(int(a), int(c)): q for q, (a, c) in enumerate(P)}
            m = len(P)
            ph_new, b_new = init_lines_fast(S, P2)
            for q, (a, c) in enumerate(P2):
                if (int(a), int(c)) in old:
                    o = old[(int(a), int(c))]
                    ph_new[q] = z[3 * n + 1 + o]
                    b_new[q] = z[3 * n + 1 + m + o]
            P = P2
            z = np.concatenate([z[:3 * n + 1], ph_new, b_new])
    return S


def repair(S):
    """Scale centres so every true overlap/near-contact becomes a clean gap."""
    cs = check.corners(S[:, 0], S[:, 1], S[:, 2])
    pairs = check.candidate_pairs(cs)
    gaps = check.pair_gaps(cs, S[:, 2], pairs)
    worst = max(0.0, -gaps.min()) if len(gaps) else 0.0
    lam = 1 + 2.5 * worst + 1e-12
    T = S.copy()
    T[:, :2] *= lam
    # walls are irrelevant (L is measured, translation free)
    return T, worst


def run_n2(n, best, out_dir, budget, rng):
    """Multistart with sepline_solve: random boxes + perturbed own packings."""
    L_cur, sq = build.build_recipe(n, best[n][1], best)
    base = np.array(sq[:n], float)
    s1 = None
    if n + 1 <= build.NMAX:
        _, s1 = build.build_recipe(n + 1, best[n + 1][1], best)
        s1 = np.array(s1[:n + 1], float)
    s0 = None
    if n - 1 >= 1:
        Lm, s0 = build.build_recipe(n - 1, best[n - 1][1], best)
        s0 = np.array(s0[:n - 1], float)
    t0 = time.time()
    found = (L_cur, None)
    it = 0
    while time.time() - t0 < budget:
        it += 1
        r = rng.random()
        if s0 is not None and rng.random() < PLUS_FRAC:
            # best of n-1 plus one square dropped at a random spot
            Lb = check.side_length(s0[:, 0], s0[:, 1], s0[:, 2])
            extra = np.array([[rng.uniform(0.5, Lb - 0.5), rng.uniform(0.5, Lb - 0.5),
                               rng.uniform(0, math.pi / 2)]])
            S = np.vstack([s0, extra]) + rng.normal(0, rng.uniform(0.01, 0.1), (n, 3))
            L0 = check.side_length(S[:, 0], S[:, 1], S[:, 2])
        elif r < RANDOM_FRAC:
            L0 = found[0] * rng.uniform(1.0, 1.08)
            S = np.stack([rng.uniform(0.5, L0 - 0.5, n), rng.uniform(0.5, L0 - 0.5, n),
                          rng.uniform(0, math.pi / 2, n)], 1)
        elif r < 0.8 and s1 is not None:
            S = np.delete(s1, rng.integers(n + 1), axis=0)
            S = S + rng.normal(0, rng.uniform(0.01, 0.2), S.shape)
            L0 = check.side_length(S[:, 0], S[:, 1], S[:, 2])
        else:
            B = found[1] if found[1] is not None else base
            S = B + rng.normal(0, rng.uniform(0.02, 0.3), B.shape)
            L0 = check.side_length(S[:, 0], S[:, 1], S[:, 2])
        try:
            R = sepline_solve(S, L0, mus=(1e1, 1e2, 1e3, 1e5, 1e7, 1e9), maxiter=2000,
                              abort_L=found[0] + 0.02)
            if R is None:
                continue
            R2, w = repair(R)
            c = certified(R2)
        except Exception:
            continue
        if c is not None and c[0] < found[0] - 1e-9:
            found = c
    if found[1] is not None:
        with open(os.path.join(out_dir, f'n{n}.json'), 'w') as fh:
            json.dump({'L': found[0], 'squares': found[1].tolist()}, fh)
    return L_cur, found[0] if found[1] is not None else None, it


def main2():
    out_dir = sys.argv[2]
    nmin, nmax, step, off = (int(a) for a in sys.argv[3:7])
    base_sec = float(sys.argv[7])
    best, _ = build.make_table(out_dir, log=lambda *a: None)
    rng = np.random.default_rng(2000 + off + nmin)
    for n in range(nmin + off, nmax + 1, step):
        if math.isqrt(n) ** 2 == n:
            continue
        Lc, Lf, it = run_n2(n, best, out_dir, base_sec * (1 + n / 25), rng)
        print(n, round(Lc, 6), None if Lf is None else round(Lf, 6), it, flush=True)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'multi':
    main2()
