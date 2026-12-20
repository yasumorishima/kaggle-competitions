"""Edge-strip family for squares-in-squares (own code, written 2026-12-19).

Layout of the box [0,L]^2 (L = k + f, 0 < f < 1):
  * block : p x q upright squares in the lower-right corner, [L-p, L] x [0, q].
  * left  : the strip [0, L-p] x [0, q] (width w1 = L-p, length q).
  * top   : the strip [0, L] x [q, L]   (width w2 = L-q, length L).
Each strip of fractional width w is filled with "bars": m = ceil(w) (or m+1)
unit squares edge to edge along the direction (cos t, sin t), where t solves
m cos t + sin t = w, so every bar touches both long walls.  Bars are stacked
along the strip with pitch 1/cos t (neighbouring bars share a long edge).
Per unit length a strip holds m cos t squares instead of floor(w): the
fractional width is used.  At the two ends of a strip the bar lattice is
cut: lattice squares that would cross the end wall (or a chosen row line r)
are dropped and the end is refilled with upright squares in the free
x-intervals of each unit row.

Everything is derived here from the geometry above; no published packing or
coordinate table is read.  `search` finds, for every n, the smallest L that
this family reaches; `build` returns explicit squares for a recipe; the
caller verifies them with check.py.

Recipe: ('strip', L, p, q, m1, ph1, rb1, rt1, m2, ph2, rb2, rt2)
  (m = 0 means the strip is filled with upright squares only.)
"""
import math
import sys

import numpy as np
try:
    from numba import njit
except ImportError:  # the submit workflow has no numba: build() also works in plain Python
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

EPS = 1e-9
NPH = 64          # bar phases tried per strip end
WIN = 6.0         # end window (rows refilled with upright squares)


@njit(cache=True)
def solve_t(m, w):
    """Angle t of a bar of m squares spanning width w (decreasing branch)."""
    lo = math.atan(1.0 / m)
    hi = math.pi / 2
    if m * math.cos(lo) + math.sin(lo) < w - 1e-12:
        return -1.0
    for _ in range(64):
        mid = (lo + hi) / 2
        if m * math.cos(mid) + math.sin(mid) > w:
            lo = mid
        else:
            hi = mid
    return hi


@njit(cache=True)
def _end(w, m, t, ph, r, win, out_x, out_y, out_a, want):
    """Bottom end of a strip [0,w] x [0, inf): bar k has its lowest corner at
    (sin t, ph + k*pitch).  Lattice squares with lowest point below r are
    dropped; rows below r are full upright rows; rows r.. win-1 get upright
    squares in their free x-intervals.  Returns the number of lattice squares
    with center y < win plus the upright squares.  With want=1 the squares are
    also written to out_* (lattice first, center y < win only)."""
    sn = math.sin(t)
    cs = math.cos(t)
    pitch = 1.0 / cs
    h = (sn + cs) / 2
    k0 = int(math.floor((-3.0 - ph - m * sn) / pitch)) - 1
    k1 = int(math.ceil((win + 3.0 - ph) / pitch)) + 1
    nmax = (k1 - k0 + 1) * m
    cx = np.empty(nmax)
    cy = np.empty(nmax)
    nk = 0
    cnt = 0
    no = 0
    for k in range(k0, k1 + 1):
        ay = ph + k * pitch
        for i in range(m):
            x = sn + (i + 0.5) * cs - 0.5 * sn
            y = ay + (i + 0.5) * sn + 0.5 * cs
            if y - h >= r - EPS and y - h >= -EPS and y - h < win + 2.0:
                cx[nk] = x
                cy[nk] = y
                nk += 1
                if y < win:
                    cnt += 1
                    if want == 1:
                        out_x[no] = x
                        out_y[no] = y
                        out_a[no] = t
                        no += 1
    nw = int(math.floor(w + EPS))
    up = r * nw
    if want == 1:
        for j in range(r):
            for i in range(nw):
                out_x[no] = i + 0.5
                out_y[no] = j + 0.5
                out_a[no] = 0.0
                no += 1
    hc = 0.5 * cs
    hs = 0.5 * sn
    dx = np.array([hc - hs, -hc - hs, -hc + hs, hc + hs])
    dy = np.array([hs + hc, -hs + hc, -hs - hc, hs - hc])
    lo_ = np.empty(nk + 1)
    hi_ = np.empty(nk + 1)
    j = r
    while j < win - 1 + EPS:
        nb = 0
        y1 = float(j)
        y2 = float(j + 1)
        for q in range(nk):
            if cy[q] + h <= y1 + EPS or cy[q] - h >= y2 - EPS:
                continue
            xmn = 1e18
            xmx = -1e18
            for e in range(4):
                xa = cx[q] + dx[e]
                ya = cy[q] + dy[e]
                xb = cx[q] + dx[(e + 1) % 4]
                yb = cy[q] + dy[(e + 1) % 4]
                if ya >= y1 and ya <= y2:
                    xmn = min(xmn, xa)
                    xmx = max(xmx, xa)
                for yy in (y1, y2):
                    if (ya - yy) * (yb - yy) < 0:
                        xx = xa + (yy - ya) / (yb - ya) * (xb - xa)
                        xmn = min(xmn, xx)
                        xmx = max(xmx, xx)
            if xmx > xmn:
                lo_[nb] = xmn
                hi_[nb] = xmx
                nb += 1
        idx = np.argsort(lo_[:nb])
        x = 0.0
        for qq in range(nb + 1):
            if qq < nb:
                a = lo_[idx[qq]]
                b = hi_[idx[qq]]
            else:
                a = w
                b = w
            if a - x >= 1 - 1e-9:
                g = int(math.floor(a - x + 1e-9))
                up += g
                if want == 1:
                    for i in range(g):
                        out_x[no] = x + i + 0.5
                        out_y[no] = j + 0.5
                        out_a[no] = 0.0
                        no += 1
            if b > x:
                x = b
        j += 1
    return cnt + up, no


@njit(cache=True)
def _mid(m, t, ph, ylo, yhi):
    sn = math.sin(t)
    cs = math.cos(t)
    pitch = 1.0 / cs
    tot = 0
    for i in range(m):
        c = ph + (i + 0.5) * sn + 0.5 * cs
        ka = int(math.ceil((ylo - c) / pitch - 1e-12))
        kb = int(math.ceil((yhi - c) / pitch - 1e-12)) - 1
        if kb >= ka:
            tot += kb - ka + 1
    return tot


@njit(cache=True)
def ends_table(w, m, nph, win):
    t = solve_t(m, w)
    E = np.full((nph, 3), -1, np.int64)
    if t < 0:
        return t, E
    pitch = 1.0 / math.cos(t)
    dum = np.empty(1)
    for i in range(nph):
        for r in range(3):
            E[i, r] = _end(w, m, t, i * pitch / nph, r, win, dum, dum, dum, 0)[0]
    return t, E


@njit(cache=True)
def strip_best(w, H, m, t, E, nph, win):
    """Best count of a w x H strip with bars of m: (count, phase idx, rb, rt).
    The top end is evaluated exactly (180-degree image of a bottom end)."""
    if t < 0 or H < 2 * win + 1:
        return -1, 0, 0, 0
    sn = math.sin(t)
    cs = math.cos(t)
    pitch = 1.0 / cs
    dum = np.empty(1)
    best = -1
    bi = 0
    brb = 0
    brt = 0
    for i in range(nph):
        ph = i * pitch / nph
        rb = 0
        eb = -1
        for r in range(3):
            if E[i, r] > eb:
                eb = E[i, r]
                rb = r
        mid = _mid(m, t, ph, win, H - win)
        ph2 = (H - (ph + m * sn + cs)) % pitch
        # quick upper bound with the table, then exact
        et = -1
        rt = 0
        for r in range(3):
            v = _end(w, m, t, ph2, r, win, dum, dum, dum, 0)[0]
            if v > et:
                et = v
                rt = r
        c = eb + mid + et
        if c > best:
            best = c
            bi = i
            brb = rb
            brt = rt
    return best, bi, brb, brt


def strip_squares(w, H, m, ph, rb, rt):
    """Explicit squares (x, y, angle) of a strip in its own frame [0,w]x[0,H]."""
    if m == 0:
        nw, nh = int(math.floor(w + EPS)), int(math.floor(H + EPS))
        return [(i + 0.5, j + 0.5, 0.0) for i in range(nw) for j in range(nh)]
    t = solve_t(m, w)
    sn, cs = math.sin(t), math.cos(t)
    pitch = 1.0 / cs
    big = 4000
    ox, oy, oa = np.empty(big), np.empty(big), np.empty(big)
    _, nb = _end(w, m, t, ph, rb, WIN, ox, oy, oa, 1)
    out = [(ox[i], oy[i], oa[i]) for i in range(nb)]
    ph2 = (H - (ph + m * sn + cs)) % pitch
    _, nt = _end(w, m, t, ph2, rt, WIN, ox, oy, oa, 1)
    out += [(w - ox[i], H - oy[i], oa[i]) for i in range(nt)]
    # middle lattice squares: center y in [WIN, H-WIN)
    k0 = int(math.floor((WIN - ph - m * sn - 2) / pitch)) - 1
    k1 = int(math.ceil((H - ph) / pitch)) + 1
    for k in range(k0, k1 + 1):
        ay = ph + k * pitch
        for i in range(m):
            x = sn + (i + 0.5) * cs - 0.5 * sn
            y = ay + (i + 0.5) * sn + 0.5 * cs
            if WIN <= y < H - WIN:
                out.append((x, y, t))
    return out


def best_strip(w, H, tables):
    """max over m of the strip count; tables: dict m -> (t, E) for this w."""
    nw, nh = int(math.floor(w + EPS)), int(math.floor(H + EPS))
    best = (nw * nh, 0, 0, 0, 0)
    for m, (t, E) in tables.items():
        c, i, rb, rt = strip_best(w, H, m, t, E, NPH, WIN)
        if c > best[0]:
            pitch = 1.0 / math.cos(t)
            best = (int(c), m, i * pitch / NPH, int(rb), int(rt))
    return best


def make_tables(w):
    tb = {}
    if w < 1.0 + 1e-6:
        return tb
    m0 = math.ceil(w - EPS)
    for m in (m0, m0 + 1):
        if m >= 2:
            t, E = ends_table(w, m, NPH, WIN)
            if t > 0:
                tb[m] = (t, E)
    return tb


def count_L(L, kmin_strip=1.3, wmax=13.5):
    """For box side L: best n over (p, q) and the recipe."""
    K = int(math.floor(L + EPS))
    ws = {}
    for j in range(1, K + 1):
        w = L - j
        if kmin_strip <= w <= wmax:
            ws[j] = make_tables(w)
    top = {q: best_strip(L - q, L, ws[q]) for q in ws}
    best = (K * K, None)
    for p in ws:
        for q in ws:
            left = best_strip(L - p, q, ws[p])
            n = p * q + left[0] + top[q][0]
            if n > best[0]:
                best = (n, ('strip', L, p, q) + left[1:] + top[q][1:])
    return best


def build(rec):
    """Explicit squares (box frame) for a recipe; returns (L, squares)."""
    _, L, p, q, m1, ph1, rb1, rt1, m2, ph2, rb2, rt2 = rec
    sq = [(L - p + i + 0.5, j + 0.5, 0.0) for i in range(p) for j in range(q)]
    for x, y, a in strip_squares(L - p, q, m1, ph1, rb1, rt1):
        sq.append((x, y, a))
    # top strip frame: across = y - q, along = x  (axes swapped -> angle -a)
    for s_, t_, a in strip_squares(L - q, L, m2, ph2, rb2, rt2):
        sq.append((t_, q + s_, (-a) % (math.pi / 2)))
    return L, sq


def search(kmin, kmax, step=5e-4, f0=0.25, log=print):
    """Scan L in [k+f0, k+1) for k in [kmin, kmax]; return {n: (L, rec)} with
    the smallest L found for each n (only the first L reaching a new n)."""
    found = {}
    for k in range(kmin, kmax + 1):
        L = k + f0
        last = -1
        while L < k + 1 - 1e-9:
            n, rec = count_L(L)
            if rec is not None and n > last:
                for nn in range(max(last + 1, k * k + 1), n + 1):
                    if nn not in found or L < found[nn][0]:
                        found[nn] = (L, rec)
                last = n
            L += step
        log(f'k={k} done, n up to {last}')
    return found


if __name__ == '__main__':
    import json
    kmin, kmax = int(sys.argv[1]), int(sys.argv[2])
    out = sys.argv[3]
    step = float(sys.argv[4]) if len(sys.argv) > 4 else 5e-4
    res = search(kmin, kmax, step)
    with open(out, 'w') as f:
        json.dump({str(n): [L, list(rec)] for n, (L, rec) in sorted(res.items())}, f)
