"""Small-n multistart from structured starts (own constructions only).

Starts: every band / bandc / brect packing (own families) with at least n
squares and side <= L_cur + SLACK, with the surplus squares removed (random
choice, or the ones nearest a box corner), lightly perturbed; plus the
current best perturbed.  Each start runs fastopt.sepline_solve with an early
cutoff: stop as soon as L after the mu=1e2 stage exceeds the best by CUT.

Usage: python3 smalln.py OUT_DIR N SECONDS [SEED]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import check  # noqa: E402
import fastopt  # noqa: E402

SQ2 = math.sqrt(2)
SLACK = 0.35
CUT = 0.03


def structured(n, Lmax):
    out = []
    C = build.band_candidates(Lmax + 1)
    for r in range(1, 8):
        for a in range(len(C)):
            for b in range(a, len(C)):
                c, c2 = C[a], C[b]
                L = (c + c2 + r * SQ2) / 2
                if L > Lmax:
                    break
                L, cnt = build.band_count(r, c, c2)
                if cnt >= n:
                    out.append((L, 'band', build.band_build(r, c, c2, 0, True)[1]))
    for r in range(1, 10):
        for c in range(0, int(Lmax) + 1):
            for c2 in range(c, int(Lmax) + 1):
                L = (c + c2 + r * SQ2) / 2
                if L > Lmax or c > L or c2 > L:
                    continue
                for e in range(0, int(L) + 1):
                    for e2 in range(max(0, e - 1), e + 2):
                        _, s = build.bandc_build(r, c, c2, e, e2)
                        if len(s) >= n:
                            out.append((L, 'bandc', s))
    out.sort(key=lambda t: t[0])
    # dedupe by (L, count)
    seen, res = set(), []
    for L, tag, s in out:
        key = (round(L, 6), len(s))
        if key not in seen:
            seen.add(key)
            res.append((L, tag, np.array(s, float)))
    return res


def main():
    out_dir, n, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rng = np.random.default_rng(seed)
    best, _ = build.make_table(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'opt'),
                              log=lambda *a: None)
    L_cur, sq = build.build_recipe(n, best[n][1], best)
    base = np.array(sq[:n], float)
    starts = structured(n, L_cur + SLACK)
    print('n', n, 'L_cur', round(L_cur, 6), 'structured starts', len(starts), flush=True)
    found = (L_cur, None)
    t0 = time.time()
    it = 0
    nst = 0
    while time.time() - t0 < secs:
        it += 1
        if starts and rng.random() < 0.7:
            L0, tag, S = starts[rng.integers(len(starts))]
            k = len(S) - n
            if k > 0:
                if rng.random() < 0.5:
                    drop = rng.choice(len(S), k, replace=False)
                else:
                    cx, cy = [(0, 0), (0, L0), (L0, 0), (L0, L0)][rng.integers(4)]
                    d = (S[:, 0] - cx) ** 2 + (S[:, 1] - cy) ** 2
                    drop = np.argsort(d)[:k]
                S = np.delete(S, drop, axis=0)
            S = S + rng.normal(0, rng.uniform(0.0, 0.15), S.shape) * np.array([1, 1, 0.5])
            nst += 1
        else:
            B = found[1] if found[1] is not None else base
            S = B + rng.normal(0, rng.uniform(0.02, 0.3), B.shape)
        L0 = check.side_length(S[:, 0], S[:, 1], S[:, 2])
        try:
            R = fastopt.sepline_solve(S, L0, mus=(1e1, 1e2, 1e3, 1e5, 1e7, 1e9), maxiter=1500,
                                      abort_L=found[0] + CUT)
            if R is None:
                continue
            R2, w = fastopt.repair(R)
            c = fastopt.certified(R2)
        except Exception:
            continue
        if c is not None and c[0] < found[0] - 1e-9:
            found = c
            print('  improved', round(c[0], 6), 'it', it, 't', round(time.time() - t0), flush=True)
    print('n', n, 'iters', it, 'structured', nst, 'best', round(found[0], 6), 'sec', round(time.time() - t0), flush=True)
    if found[1] is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f'n{n}.json'), 'w') as fh:
            json.dump({'L': found[0], 'squares': found[1].tolist()}, fh)


if __name__ == '__main__':
    main()
