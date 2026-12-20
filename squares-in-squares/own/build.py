"""Own constructions for squares-in-squares (all n = 1..1000).

Every packing here is generated from formulas written for this repo; no
published coordinate table or notebook is read.

Families
--------
grid  : ceil(sqrt n) axis grid.
band  : 45-degree diagonal band (Goebel-type, written from scratch).  The
        square [0,L]^2 is cut by the lines x+y=c and x+y=2L-c2.  Below/above
        them sit axis staircases anchored at the lower-left / upper-right
        corner; between them r rows of squares rotated by 45 degrees run along
        the anti-diagonal.  L = (c + c2 + r*sqrt2)/2.  The count only jumps when
        c or c2 crosses an integer or a multiple of 1/sqrt2, so enumerating
        c, c2 over that set is exact for the family.  Small cases also try
        dropping band squares and filling the free corners greedily.
lift  : any packing P of side m+d (0<d<1) placed in the top-right corner of a
        side k+d square, the rest filled by an axis grid: n = k^2 - m^2 + |P|.
sub   : a packing for n' >= n with the extra squares removed (L(n) is
        non-increasing envelope).
opt   : (optional) local optimizer results, see opt.py.

Layouts are built with exact touching contacts in float64, then all centers
are scaled by (1+GAP) which separates every touching pair by >= GAP while the
side grows by at most GAP*L.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check  # noqa: E402

SQ2 = math.sqrt(2.0)
GAP = 3e-8
EPS = 1e-9
NMAX = 1000
Q = math.pi / 4


# ---------------------------------------------------------------------------
# geometry helpers (layout space, squares = (cx, cy, angle))
# ---------------------------------------------------------------------------

def sq_corners(s):
    cx, cy, a = s
    c, si = math.cos(a), math.sin(a)
    h = 0.5
    d1 = (h * c - h * si, h * si + h * c)
    d2 = (-h * c - h * si, -h * si + h * c)
    return [(cx + d1[0], cy + d1[1]), (cx + d2[0], cy + d2[1]),
            (cx - d1[0], cy - d1[1]), (cx - d2[0], cy - d2[1])]


def overlap(s1, s2, tol=EPS):
    if abs(s1[0] - s2[0]) > 1.4143 or abs(s1[1] - s2[1]) > 1.4143:
        return False
    c1, c2 = sq_corners(s1), sq_corners(s2)
    for a in (s1[2], s2[2]):
        for ax, ay in ((math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))):
            p1 = [ax * x + ay * y for x, y in c1]
            p2 = [ax * x + ay * y for x, y in c2]
            if min(max(p1), max(p2)) - max(min(p1), min(p2)) <= tol:
                return False
    return True


def inside(s, L, tol=EPS):
    for x, y in sq_corners(s):
        if x < -tol or y < -tol or x > L + tol or y > L + tol:
            return False
    return True


def inside_rect(s, W, H, tol=EPS):
    for x, y in sq_corners(s):
        if x < -tol or y < -tol or x > W + tol or y > H + tol:
            return False
    return True


class Grid:
    """Spatial hash for greedy insertion."""

    def __init__(self):
        self.b = {}

    def key(self, s):
        return (int(math.floor(s[0])), int(math.floor(s[1])))

    def add(self, s):
        self.b.setdefault(self.key(s), []).append(s)

    def hits(self, s):
        kx, ky = self.key(s)
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for t in self.b.get((kx + dx, ky + dy), ()):
                    if overlap(s, t):
                        return True
        return False


# ---------------------------------------------------------------------------
# band family
# ---------------------------------------------------------------------------

def stair_count(c, L):
    tot = 0
    j = 0
    while j + 1 <= L + EPS:
        m = math.floor(min(L, c - j - 1) + EPS)
        if m <= 0:
            break
        tot += m
        j += 1
    return tot


def band_rows(r, c, L):
    def h(s):
        return s / SQ2 if s <= L else (2 * L - s) / SQ2
    out = []
    for t in range(r):
        s0 = c + t * SQ2
        s1 = s0 + SQ2
        out.append((s0, max(0, math.floor(2 * min(h(s0), h(s1)) + EPS))))
    return out


def band_count(r, c, c2):
    L = (c + c2 + r * SQ2) / 2
    return L, stair_count(c, L) + stair_count(c2, L) + sum(m for _, m in band_rows(r, c, L))


def band_build(r, c, c2, drop=0, greedy=False):
    L = (c + c2 + r * SQ2) / 2
    sqs = []
    for cc, mirror in ((c, False), (c2, True)):
        j = 0
        while j + 1 <= L + EPS:
            m = math.floor(min(L, cc - j - 1) + EPS)
            if m <= 0:
                break
            for i in range(m):
                x, y = i + 0.5, j + 0.5
                sqs.append((L - x, L - y, 0.0) if mirror else (x, y, 0.0))
            j += 1
    eu = (1 / SQ2, -1 / SQ2)
    es = (1 / SQ2, 1 / SQ2)
    for s0, m in band_rows(r, c, L):
        m = m - drop
        if m <= 0:
            continue
        w = s0 / SQ2 + 0.5
        for i in range(m):
            u = -m / 2 + 0.5 + i
            sqs.append((u * eu[0] + w * es[0], u * eu[1] + w * es[1], Q))
    if greedy:
        sqs = greedy_fill(sqs, L)
    return L, sqs


def band_build2(r, c, c2, spec):
    """Band with per-row choices.  spec[t] = (drop, pos): row t keeps m-drop
    squares, packed at the start (pos=0), centred (1) or at the end (2) of
    its free chord.  Free corners are then filled greedily (axis squares)."""
    L = (c + c2 + r * SQ2) / 2
    sqs = []
    for cc, mirror in ((c, False), (c2, True)):
        j = 0
        while j + 1 <= L + EPS:
            m = math.floor(min(L, cc - j - 1) + EPS)
            if m <= 0:
                break
            for i in range(m):
                x, y = i + 0.5, j + 0.5
                sqs.append((L - x, L - y, 0.0) if mirror else (x, y, 0.0))
            j += 1
    eu = (1 / SQ2, -1 / SQ2)
    es = (1 / SQ2, 1 / SQ2)
    LS = L * SQ2
    for t in range(r):
        s0 = c + t * SQ2
        w = s0 / SQ2 + 0.5
        lo, hi = -1e18, 1e18
        for b in (w - 0.5, w + 0.5):
            lo = max(lo, -b, b - LS)
            hi = min(hi, LS - b, b)
        m = math.floor(hi - lo + EPS)
        drop, pos = spec[t]
        k = m - drop
        if k <= 0:
            continue
        for i in range(k):
            if pos == 0:
                u = lo + 0.5 + i
            elif pos == 2:
                u = hi - 0.5 - i
            else:
                u = (lo + hi) / 2 + (i - (k - 1) / 2)
            sqs.append((u * eu[0] + w * es[0], u * eu[1] + w * es[1], Q))
    return L, greedy_fill(sqs, L)


def band_build3(r, c, c2, spec, i, j):
    """Band of band_build2 inside the rectangle [0,W]x[0,H] (W=L-i, H=L-j)
    with i axis columns on the right and j axis rows on top.  The 45-degree
    lines are x+y=c and x+y=W+H-c2, so W+H = c+c2+r*sqrt2.  spec=None keeps
    every row full and skips the greedy fill."""
    L = (c + c2 + r * SQ2 + i + j) / 2
    W, H = L - i, L - j
    sqs = []
    for cc, mirror in ((c, False), (c2, True)):
        jj = 0
        while jj + 1 <= H + EPS:
            m = math.floor(min(W, cc - jj - 1) + EPS)
            if m <= 0:
                break
            for ii in range(m):
                x, y = ii + 0.5, jj + 0.5
                sqs.append((W - x, H - y, 0.0) if mirror else (x, y, 0.0))
            jj += 1
    eu = (1 / SQ2, -1 / SQ2)
    es = (1 / SQ2, 1 / SQ2)
    for t in range(r):
        w = (c + t * SQ2) / SQ2 + 0.5
        lo, hi = -1e18, 1e18
        for b in (w - 0.5, w + 0.5):
            lo = max(lo, -b, b - H * SQ2)
            hi = min(hi, W * SQ2 - b, b)
        m = math.floor(hi - lo + EPS)
        drop, pos = spec[t] if spec is not None else (0, 0)
        k = m - drop
        for q in range(max(0, k)):
            if pos == 0:
                u = lo + 0.5 + q
            elif pos == 2:
                u = hi - 0.5 - q
            else:
                u = (lo + hi) / 2 + (q - (k - 1) / 2)
            sqs.append((u * eu[0] + w * es[0], u * eu[1] + w * es[1], Q))
    if spec is not None:
        sqs = greedy_fill(sqs, W, H)
    K = math.floor(L + EPS)
    for jj in range(j):
        sqs += [(ii + 0.5, H + jj + 0.5, 0.0) for ii in range(K)]
    for ii in range(i):
        sqs += [(W + ii + 0.5, jj + 0.5, 0.0) for jj in range(math.floor(H + EPS))]
    return L, sqs


def brect_build(r, c, c2, e, p):
    """Tilted block: r rows x p squares at 45 degrees forming an exact
    rectangle whose long sides lie on x+y=c and x+y=c+r*sqrt2 (box side
    L=(c+c2+r*sqrt2)/2) and whose short sides are flush lines x-y=-L+e and
    x-y=-L+e+p*sqrt2.  Unlike the band (rows run wall to wall and end in
    45-degree triangles at the walls), the short ends face axis staircases
    filled greedily from the box corners: the block's whole boundary is a
    45-degree staircase (0.354 per unit length), while a band also pays
    0.354 per unit of the longer wall contact at each end (about 0.29 per
    row in total).  Returns (L, squares) or (L, None) if the block does
    not fit."""
    L = (c + c2 + r * SQ2) / 2
    eu = (1 / SQ2, -1 / SQ2)
    es = (1 / SQ2, 1 / SQ2)
    ulo = (-L + e) / SQ2
    sqs = []
    for t in range(r):
        w = (c + t * SQ2) / SQ2 + 0.5
        for q in range(p):
            u = ulo + 0.5 + q
            s = (u * eu[0] + w * es[0], u * eu[1] + w * es[1], Q)
            if not inside(s, L):
                return L, None
            sqs.append(s)
    return L, greedy_fill(sqs, L)


def zone_fill(sqs, L, c, c2):
    """Greedy axis fill where each candidate is first taken from the lattice
    of the box corner that owns its zone (below x+y=c: lower-left; above
    x+y=2L-c2: upper-right; else the top-left / bottom-right corner by the
    side of x=y), then a last pass over all four lattices.  On a plain band
    this reproduces the exact staircases (greedy_fill does not)."""
    g = Grid()
    for s in sqs:
        g.add(s)
    out = list(sqs)
    K = int(math.floor(L + EPS))

    def zone(x, y):
        if x + y < c + 1e-9:
            return 0
        if x + y > 2 * L - c2 - 1e-9:
            return 3
        return 1 if x < y else 2
    cand = []
    for i in range(K):
        for j in range(K):
            for z, (x, y) in enumerate(((i + 0.5, j + 0.5), (i + 0.5, L - j - 0.5),
                                        (L - i - 0.5, j + 0.5), (L - i - 0.5, L - j - 0.5))):
                cand.append((0 if zone(x, y) == z else 1, i + j, (x, y, 0.0)))
    cand.sort(key=lambda t: (t[0], t[1]))
    for _, _, s in cand:
        if inside(s, L) and not g.hits(s):
            g.add(s)
            out.append(s)
    return out


def bandc_build(r, c, c2, e, e2):
    """Band whose rows are also cut by the flush lines x-y=-L+e (top-left
    corner) and x-y=L-e2 (bottom-right corner).  A row cut on one side is
    packed against that line (so the corner staircase meets a straight edge),
    otherwise against the start of its free chord.  e=e2=0 is the plain band;
    large cuts give the tilted block of brect_build.  Axis squares by
    zone_fill."""
    L = (c + c2 + r * SQ2) / 2
    LS = L * SQ2
    eu = (1 / SQ2, -1 / SQ2)
    es = (1 / SQ2, 1 / SQ2)
    ul, uh = (-L + e) / SQ2, (L - e2) / SQ2
    sqs = []
    for t in range(r):
        w = (c + t * SQ2) / SQ2 + 0.5
        lo, hi = -1e18, 1e18
        for b in (w - 0.5, w + 0.5):
            lo = max(lo, -b, b - LS)
            hi = min(hi, LS - b, b)
        cutlo, cuthi = ul > lo, uh < hi
        a, bnd = max(lo, ul), min(hi, uh)
        m = math.floor(bnd - a + 1e-9)
        if m <= 0:
            continue
        if cuthi and not cutlo:
            start = bnd - m
        elif cutlo or cuthi:
            start = a
        else:
            start = (a + bnd) / 2 - m / 2
        for q in range(m):
            u = start + 0.5 + q
            sqs.append((u * eu[0] + w * es[0], u * eu[1] + w * es[1], Q))
    return L, zone_fill(sqs, L, c, c2)


def greedy_fill(sqs, L, H=None):
    W = L
    if H is None:
        H = L
    g = Grid()
    for s in sqs:
        g.add(s)
    out = list(sqs)
    KX = int(math.floor(W + EPS))
    KY = int(math.floor(H + EPS))
    cand = []
    for i in range(KX):
        for j in range(KY):
            for (x, y) in ((i + 0.5, j + 0.5), (i + 0.5, H - j - 0.5),
                           (W - i - 0.5, j + 0.5), (W - i - 0.5, H - j - 0.5)):
                cand.append((i + j, (x, y, 0.0)))
    cand.sort(key=lambda t: t[0])
    for _, s in cand:
        if inside_rect(s, W, H) and not g.hits(s):
            g.add(s)
            out.append(s)
    return out


def band_candidates(Lmax=33.0):
    vals = set()
    for i in range(0, int(Lmax) + 2):
        vals.add(float(i))
    m = 0
    while m / SQ2 <= Lmax + 1:
        vals.add(m / SQ2)
        m += 1
    return sorted(vals)


# ---------------------------------------------------------------------------
# best table with recipes
# ---------------------------------------------------------------------------

def grid_recipe(n):
    return math.ceil(math.sqrt(n) - 1e-12), ('grid',)


def build_recipe(n, rec, best):
    kind = rec[0]
    if kind == 'grid':
        k = math.ceil(math.sqrt(n) - 1e-12)
        sqs = [(i + 0.5, j + 0.5, 0.0) for j in range(k) for i in range(k)][:n]
        return float(k), sqs
    if kind == 'band':
        _, r, c, c2, drop, greedy = rec
        L, sqs = band_build(r, c, c2, drop, greedy)
        return L, sqs
    if kind == 'bandx':
        _, r, c, c2, spec = rec
        return band_build2(r, c, c2, spec)
    if kind == 'bandr':
        _, r, c, c2, spec, i, j = rec
        return band_build3(r, c, c2, spec, i, j)
    if kind == 'bandc':
        _, r, c, c2, e, e2 = rec
        return bandc_build(r, c, c2, e, e2)
    if kind == 'brect':
        _, r, c, c2, e, p = rec
        return brect_build(r, c, c2, e, p)
    if kind == 'strip':
        import strip  # noqa: E402  (own edge-strip family, numba)
        return strip.build(rec)
    if kind == 'lift':
        _, n0, k = rec
        L0, small = build_recipe(n0, best[n0][1], best)
        m = math.floor(L0 + EPS)
        d = L0 - m
        L = k + d
        off = k - m
        sqs = [(x + off, y + off, a) for x, y, a in small]
        sqs += [(i + 0.5, j + 0.5, 0.0) for i in range(off) for j in range(k)]
        sqs += [(off + i + 0.5, j + 0.5, 0.0) for i in range(m) for j in range(off)]
        return L, sqs
    if kind == 'sub':
        _, n1 = rec
        L, sqs = build_recipe(n1, best[n1][1], best)
        return L, sqs
    if kind == 'opt':
        _, path = rec
        with open(path) as f:
            d = json.load(f)
        return d['L'], [tuple(s) for s in d['squares']]
    raise ValueError(rec)


def take_n(sqs, n, L):
    """Keep n squares; drop those farthest from the lower-left so the box stays."""
    if len(sqs) == n:
        return sqs
    return sqs[:n]


def make_table(opt_dir=None, log=print):
    best = {n: grid_recipe(n) for n in range(1, NMAX + 1)}
    fam = {}

    def offer(n, L, rec):
        if 1 <= n <= NMAX and L < best[n][0] - 1e-12:
            best[n] = (L, rec)
            fam[n] = rec[0]

    # band, analytic enumeration
    C = band_candidates()
    for r in range(1, 15):
        for a in range(len(C)):
            for b in range(a, len(C)):
                c, c2 = C[a], C[b]
                L, cnt = band_count(r, c, c2)
                if L > 33:
                    break
                if cnt >= 1:
                    offer(min(cnt, NMAX), L, ('band', r, c, c2, 0, False))
    # band small: drop + greedy corners (explicit)
    for r in range(1, 4):
        for a in range(len(C)):
            for b in range(a, len(C)):
                c, c2 = C[a], C[b]
                L = (c + c2 + r * SQ2) / 2
                if L > 11:
                    break
                for drop in (0, 1, 2):
                    L, sqs = band_build(r, c, c2, drop, True)
                    offer(min(len(sqs), NMAX), L, ('band', r, c, c2, drop, True))
    # band with per-row drops/positions + greedy corners (recipes found by a
    # search over this family, stored as parameters only)
    bx = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'bandx.json')
    if os.path.exists(bx):
        with open(bx) as f:
            for r, c, c2, spec in json.load(f):
                spec = tuple(tuple(s) for s in spec)
                L, sqs = band_build2(r, c, c2, spec)
                offer(min(len(sqs), NMAX), L, ('bandx', r, c, c2, spec))
    # band in an (L-i)x(L-j) rectangle plus i axis columns / j axis rows
    br = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'bandr.json')
    if os.path.exists(br):
        with open(br) as f:
            for r, c, c2, spec, i, j in json.load(f):
                spec = None if spec is None else tuple(tuple(s) for s in spec)
                L, sqs = band_build3(r, c, c2, spec, i, j)
                offer(min(len(sqs), NMAX), L, ('bandr', r, c, c2, spec, i, j))
    # tilted rectangle block with flush ends (recipes from a search over the
    # family's integer parameters, stored as parameters only)
    bt = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'brect.json')
    if os.path.exists(bt):
        with open(bt) as f:
            for r, c, c2, e, p in json.load(f):
                L, sqs = brect_build(r, c, c2, e, p)
                if sqs is not None:
                    offer(min(len(sqs), NMAX), L, ('brect', r, c, c2, e, p))
    # band cut by flush lines at the two band-end corners (search recipes)
    bcp = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'bandc.json')
    if os.path.exists(bcp):
        with open(bcp) as f:
            for r, c, c2, e, e2 in json.load(f):
                L, sqs = bandc_build(r, c, c2, e, e2)
                offer(min(len(sqs), NMAX), L, ('bandc', r, c, c2, e, e2))
    # edge strips of tilted bars (own/strip.py; recipes from its search, parameters only)
    sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'strip.json')
    if os.path.exists(sp):
        import strip  # noqa: E402
        with open(sp) as f:
            for key, (L, rec) in json.load(f).items():
                if L < best[min(int(key), NMAX)][0] - 1e-12:
                    rec = tuple(rec)
                    L2, sqs = strip.build(rec)
                    offer(min(len(sqs), NMAX), L2, rec)
    # optimizer results
    if opt_dir and os.path.isdir(opt_dir):
        for fn in os.listdir(opt_dir):
            if fn.endswith('.json'):
                p = os.path.join(opt_dir, fn)
                with open(p) as f:
                    d = json.load(f)
                offer(len(d['squares']), d['L'], ('opt', p))
    # lift + envelope until stable
    for it in range(6):
        changed = False
        for n0 in range(1, NMAX + 1):
            L0 = best[n0][0]
            m = math.floor(L0 + EPS)
            d = L0 - m
            if d < 1e-9:
                continue
            for k in range(m + 1, 33):
                n = k * k - m * m + n0
                if n > NMAX:
                    break
                if k + d < best[n][0] - 1e-12:
                    offer(n, k + d, ('lift', n0, k))
                    changed = True
        for n in range(NMAX - 1, 0, -1):
            if best[n + 1][0] < best[n][0] - 1e-12:
                best[n] = (best[n + 1][0], ('sub', n + 1))
                fam[n] = 'sub'
                changed = True
        if not changed:
            break
    return best, fam


def family_of(n, best):
    rec = best[n][1]
    while rec[0] == 'sub':
        rec = best[rec[1]][1]
    if rec[0] == 'lift':
        return 'lift(' + family_of(rec[1], best) + ')'
    return rec[0]


def write_submission(best, out_csv, log=print):
    rows = []
    stats = []
    lam = 1.0 + GAP
    for n in range(1, NMAX + 1):
        L, sqs = build_recipe(n, best[n][1], best)
        if len(sqs) < n:
            raise RuntimeError(f'n={n}: recipe gave {len(sqs)} squares')
        sqs = take_n(sqs, n, L)
        xs = [lam * s[0] for s in sqs]
        ys = [lam * s[1] for s in sqs]
        an = [s[2] for s in sqs]
        ok, Lc, mg, bad = check.check_puzzle(xs, ys, an)
        if not ok:
            log(f'n={n}: own check FAILED ({bad} pairs, min gap {mg:.2e}); falling back to grid')
            L, sqs = build_recipe(n, ('grid',), best)
            xs = [lam * s[0] for s in sqs]
            ys = [lam * s[1] for s in sqs]
            an = [0.0] * n
            ok, Lc, mg, bad = check.check_puzzle(xs, ys, an)
        for i in range(n):
            rows.append((n, i, repr(float(xs[i])), repr(float(ys[i])), repr(float(an[i]))))
        stats.append((n, Lc, family_of(n, best), ok))
    with open(out_csv, 'w') as f:
        f.write('id,n,square_id,x,y,angle\n')
        for idx, (n, i, x, y, a) in enumerate(rows):
            f.write(f'{idx},{n},{i},{x},{y},{a}\n')
    return stats


def main():
    out = sys.argv[1]
    opt_dir = sys.argv[2] if len(sys.argv) > 2 else None
    best, fam = make_table(opt_dir)
    stats = write_submission(best, out)
    total = sum(L / math.sqrt(n) - 1 for n, L, _, _ in stats)
    grid = sum(check.grid_score(n) for n in range(1, NMAX + 1))
    nimp = sum(1 for n, L, _, _ in stats if L < math.ceil(math.sqrt(n) - 1e-12) - 1e-6)
    print(f'total={total:.6f} grid={grid:.6f} improved_n={nimp} all_ok={all(s[3] for s in stats)}')
    summ = os.path.splitext(out)[0] + '_summary.json'
    with open(summ, 'w') as f:
        json.dump([{'n': n, 'L': L, 'family': fm, 'ok': ok} for n, L, fm, ok in stats], f)


if __name__ == '__main__':
    main()
