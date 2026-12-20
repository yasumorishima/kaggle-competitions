"""Search build.bandc_build over (r, c, c2, e, e2) and keep recipes that beat
a per_n table (parameters only).

Usage: python3 bandc_search.py PART NPARTS OUT.json PER_N.csv [RMAX] [WL] [MODE]
  MODE ii (default): c, c2 integers; is: c integer, c2 a multiple of
  1/sqrt2 (either order); ss: both multiples of 1/sqrt2.
  Configurations whose side L cannot help even with L^2 - WL*L squares
  (default WL=0.88, below every efficiency seen) are skipped.
"""
import csv
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402

SQ2 = math.sqrt(2)


def main():
    part, nparts, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    ours = {int(r['n']): float(r['L']) for r in csv.DictReader(open(sys.argv[4]))}
    rmax = int(sys.argv[5]) if len(sys.argv) > 5 else 45
    wl = float(sys.argv[6]) if len(sys.argv) > 6 else 0.88
    mode = sys.argv[7] if len(sys.argv) > 7 else 'ii'
    vi = [float(i) for i in range(0, 33)]
    vs = [m / SQ2 for m in range(0, 47)]
    A, B = {'ii': (vi, vi), 'is': (vi, vs), 'ss': (vs, vs)}[mode]
    jobs = []
    for r in range(1, rmax + 1):
        for a in A:
            for b in B:
                if mode != 'is' and b < a:
                    continue
                if abs(a - b) > 3.01:
                    continue
                L = (a + b + r * SQ2) / 2
                if L > 32.0 or L < 2 or a > L or b > L:
                    continue
                nmax = min(1000, math.floor(L * L - wl * L))
                lo = max(1, math.floor((L - 1) ** 2))
                if not any(ours[n] > L + 1e-9 for n in range(lo, nmax + 1)):
                    continue
                jobs.append((r, a, b, L))
                if mode == 'is':
                    jobs.append((r, b, a, L))
    jobs = jobs[part::nparts]
    print('jobs', len(jobs), flush=True)
    res = []
    t0 = time.time()
    for r, c, c2, L in jobs:
        emin = (abs(c2 - c) + r * SQ2) / 2
        es = sorted({0} | set(range(max(0, math.floor(emin) - 3), math.floor(emin) + 5)))
        best = {}
        for e in es:
            for e2 in range(max(0, e - 2), e + 3):
                if e2 not in es and e2 != 0:
                    pass
                _, s = build.bandc_build(r, c, c2, e, e2)
                n = min(len(s), 1000)
                if ours[n] > L + 1e-9 and n not in best:
                    best[n] = (r, c, c2, e, e2)
        res.extend(best.values())
    print('done', len(res), 'sec', round(time.time() - t0), flush=True)
    json.dump(res, open(out, 'w'))


if __name__ == '__main__':
    main()
