"""Own feasibility checker and side-length computation for squares-in-squares.

Independent of the organizer metric.  For every pair of squares whose padded
bounding boxes meet, run the separating-axis test (4 axes) in float64 and
record the best separation gap.  A puzzle is accepted when every candidate
pair has a gap >= MARGIN on some axis.  Our builder places squares with a
deliberate gap of ~3e-8, so a float64 decision with MARGIN = 1.5e-8 is far
from rounding noise (~1e-14 at coordinates <= 32), and the organizer's float
stage (undecided band 1e-8) also decides those pairs without escalation.

Usage:
  python3 check.py SUB.csv            # check all n, print summary
  python3 check.py SUB.csv 1 5 10     # only these n
"""
import csv
import math
import sys
from collections import defaultdict

import numpy as np

MARGIN = 1.5e-8


def corners(xs, ys, an):
    """Corner arrays (k,4,2) of unit squares; same corner order as the metric."""
    c, s = np.cos(an), np.sin(an)
    h = 0.5
    dx1, dy1 = h * c - h * s, h * s + h * c
    dx2, dy2 = -h * c - h * s, -h * s + h * c
    out = np.empty((len(xs), 4, 2))
    out[:, 0, 0], out[:, 0, 1] = xs + dx1, ys + dy1
    out[:, 1, 0], out[:, 1, 1] = xs + dx2, ys + dy2
    out[:, 2, 0], out[:, 2, 1] = xs - dx1, ys - dy1
    out[:, 3, 0], out[:, 3, 1] = xs - dx2, ys - dy2
    return out


def side_length(xs, ys, an):
    cs = corners(np.asarray(xs, float), np.asarray(ys, float), np.asarray(an, float))
    return max(cs[:, :, 0].max() - cs[:, :, 0].min(), cs[:, :, 1].max() - cs[:, :, 1].min())


def candidate_pairs(cs, pad=1e-6):
    lo = cs.min(axis=1) - pad
    hi = cs.max(axis=1) + pad
    k = len(cs)
    if k < 2:
        return np.zeros((0, 2), int)
    # bucket grid on box centers (squares have bbox <= sqrt2)
    cell = 1.5
    keys = np.floor((lo + hi) / 2 / cell).astype(int)
    buckets = defaultdict(list)
    for i, (a, b) in enumerate(keys):
        buckets[(a, b)].append(i)
    pairs = []
    for (a, b), idx in buckets.items():
        nb = []
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                nb.extend(buckets.get((a + da, b + db), ()))
        nb = np.array(nb)
        for i in idx:
            js = nb[nb > i]
            if len(js) == 0:
                continue
            ok = ~((hi[i, 0] < lo[js, 0]) | (hi[js, 0] < lo[i, 0]) |
                   (hi[i, 1] < lo[js, 1]) | (hi[js, 1] < lo[i, 1]))
            for j in js[ok]:
                pairs.append((i, j))
    return np.array(pairs, int).reshape(-1, 2)


def pair_gaps(cs, an, pairs):
    """Best SAT separation gap per pair (positive = separated by that much)."""
    if len(pairs) == 0:
        return np.zeros(0)
    i, j = pairs[:, 0], pairs[:, 1]
    best = np.full(len(pairs), -np.inf)
    for ang in (an[i], an[j]):
        for ax, ay in ((np.cos(ang), np.sin(ang)), (-np.sin(ang), np.cos(ang))):
            pi = cs[i, :, 0] * ax[:, None] + cs[i, :, 1] * ay[:, None]
            pj = cs[j, :, 0] * ax[:, None] + cs[j, :, 1] * ay[:, None]
            overlap = np.minimum(pi.max(1), pj.max(1)) - np.maximum(pi.min(1), pj.min(1))
            best = np.maximum(best, -overlap)
    return best


def check_puzzle(xs, ys, an):
    """Return (ok, L, min_gap, n_bad)."""
    xs, ys, an = (np.asarray(v, float) for v in (xs, ys, an))
    cs = corners(xs, ys, an)
    L = max(cs[:, :, 0].max() - cs[:, :, 0].min(), cs[:, :, 1].max() - cs[:, :, 1].min())
    pairs = candidate_pairs(cs)
    g = pair_gaps(cs, an, pairs)
    mg = float(g.min()) if len(g) else math.inf
    bad = int((g < MARGIN).sum())
    return bad == 0, float(L), mg, bad


def read_sub(path):
    pz = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            pz[int(r['n'])].append((int(r['square_id']), float(r['x']), float(r['y']), float(r['angle'])))
    return pz


def score_n(n, L):
    return L / math.sqrt(n) - 1


def grid_score(n):
    return math.ceil(math.sqrt(n)) / math.sqrt(n) - 1


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:]]
    pz = read_sub(path)
    total = 0.0
    nbad = 0
    for n in range(1, 1001):
        if only and n not in only:
            continue
        rows = sorted(pz.get(n, []))
        if len(rows) != n or [r[0] for r in rows] != list(range(n)):
            total += grid_score(n)
            nbad += 1
            print(f'n={n}: bad rows')
            continue
        ok, L, mg, bad = check_puzzle([r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows])
        if not ok or L < math.sqrt(n) - 1e-7:
            total += grid_score(n)
            nbad += 1
            print(f'n={n}: INFEASIBLE bad_pairs={bad} min_gap={mg:.3e}')
        else:
            total += score_n(n, L)
            if only:
                print(f'n={n}: L={L:.12f} min_gap={mg:.3e}')
    print(f'total={total:.6f} infeasible={nbad}')


if __name__ == '__main__':
    main()
