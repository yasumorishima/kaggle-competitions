"""Search the tilted-rectangle family (build.brect_build) over its integer
parameters and keep every recipe whose count beats the plain band at the
same side.  Recipes are parameters only (r, c, c2, e, p).

Usage: python3 brect_search.py PART NPARTS OUT.json [PER_N.csv] [RMAX]
  PER_N.csv (optional): a per_n table; configurations that cannot beat it
  even with band_count + r + 4 squares are skipped.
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
    ours = None
    if len(sys.argv) > 4:
        ours = {int(r['n']): float(r['L']) for r in csv.DictReader(open(sys.argv[4]))}
    rmax = int(sys.argv[5]) if len(sys.argv) > 5 else 45
    jobs = []
    for r in range(1, rmax + 1):
        for c in range(0, 33):
            for c2 in range(c, 33):
                L = (c + c2 + r * SQ2) / 2
                if L > 32.0 or L < 2 or c > L or c2 > L:
                    continue
                _, bc = build.band_count(r, c, c2)
                if ours is not None:
                    hi = min(1000, bc + r + 4)
                    if not any(ours[n] > L + 1e-9 for n in range(max(1, bc + 1), hi + 1)):
                        continue
                jobs.append((r, c, c2, L, bc))
    jobs = jobs[part::nparts]
    res = []
    t0 = time.time()
    for r, c, c2, L, bc in jobs:
        emin = (abs(c2 - c) + r * SQ2) / 2
        best = (0, None)
        for e in range(max(0, math.floor(emin) - 1), math.floor(emin) + 3):
            for p in range(min(60, math.floor(L * SQ2 - e / SQ2 + 1e-9)), 0, -1):
                if build.brect_build(r, c, c2, e, p)[1] is None:
                    continue
                for pp in (p, p - 1, p - 2):
                    if pp >= 1:
                        _, s = build.brect_build(r, c, c2, e, pp)
                        if s is not None and len(s) > best[0]:
                            best = (len(s), (e, pp))
                break
        if best[1] is not None and best[0] > bc:
            res.append((r, c, c2, best[1][0], best[1][1]))
    print('jobs', len(jobs), 'kept', len(res), 'sec', round(time.time() - t0), flush=True)
    json.dump(res, open(out, 'w'))


if __name__ == '__main__':
    main()
