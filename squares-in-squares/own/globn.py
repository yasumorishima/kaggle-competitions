"""Large-n cycle step with a GLOBAL relax (own code, 2026-12-20).

bign.py adds missing squares with a local relax (a window around a hole,
everything else held fixed).  In the strip packings the bars span the strip
wall to wall, so a window cannot absorb one more square: on 12-20 bign found
nothing in 3 x 600 s (n=380, 414, 545).  Here every square is free: one extra
square is dropped into a hole and the whole packing is relaxed with
fastopt.energy_grad (all 3n variables, L-BFGS-B) while the box is shrunk from
L_t*1.004 to L_t, so the strain spreads through the whole strip instead of a
window.  First test on 12-20: n=378, strip L-shape at L=19.99 holds 377, the
global relax placed the 378th square on the 5th try (38 s), 19.9975 -> 19.99.

For one n: pick a side L_t a little below the current L(n), build the best
edge-strip packing at L_t (own/strip.py, widths up to the full box), add the
missing n-c squares (c >= n-MAXJ) one by one with the global relax, then
shrink the box as far as the basin allows (fastopt.squeeze).  A packing that
our own checker certifies and that beats the current table is written to
OUT_DIR/n{n}.json (same format as data/opt).

Usage: python3 globn.py OUT_DIR N SECONDS [SEED] [L_CUR]
"""
import os as _os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    _os.environ.setdefault(_v, '1')
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import fastopt  # noqa: E402
import insert  # noqa: E402
import strip  # noqa: E402

MAXJ = 3          # most squares to add to a strip packing
TRIES = 6         # global-relax tries per added square
STAGES = (1.004, 1.002, 1.001, 1.0)   # box continuation (factor on L_t)


def global_add(S, L_t, rng, deadline):
    """Add one square to S (feasible at L_t) with a global relax; None on failure."""
    hs = insert.holes(S, L_t, k=12)
    if not hs:
        return None
    for _ in range(TRIES):
        if time.time() > deadline:
            return None
        p = hs[rng.integers(len(hs))]
        T = np.vstack([S, [[p[0], p[1], rng.uniform(0, math.pi / 2)]]])
        T[:, :2] += rng.normal(0, 0.02, (len(T), 2))
        m = len(T)
        z = np.concatenate([T[:, 0], T[:, 1], T[:, 2]])
        for f in STAGES:
            Lb = L_t * f if f > 1 else L_t + 1e-6
            r = minimize(fastopt.energy_grad, z, args=(m, Lb, fastopt.MARGIN), jac=True, method='L-BFGS-B',
                         options={'maxiter': 4000, 'ftol': 0.0, 'gtol': 0.0, 'maxcor': 30})
            z = r.x
        if r.fun == 0.0:
            return np.stack([z[:m], z[m:2 * m], z[2 * m:]], 1)
    return None


def run(out_dir, n, seconds, seed, L_cur=None):
    rng = np.random.default_rng(seed)
    if L_cur is None:
        best, _ = build.make_table(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'opt'),
                                   log=lambda *a: None)
        L_cur = best[n][0]
    deadline = time.time() + seconds
    found = None
    tried = 0
    while time.time() < deadline - 5:
        tried += 1
        ref = found[0] if found is not None else L_cur
        L_t = ref - rng.choice([0.0005, 0.002, 0.005, 0.01, 0.02, 0.04]) - rng.uniform(0, 0.0005)
        c, rec = strip.count_L(L_t, wmax=40.0)
        if rec is None or c < n - MAXJ:
            continue
        L_t, sq = strip.build(rec)
        S = np.array(sq, float)
        if c >= n:
            # drop the surplus at random: the holes let the squeeze shrink the box
            keep = rng.permutation(len(S))[:n]
            S = S[np.sort(keep)]
        else:
            while S is not None and len(S) < n:
                S = global_add(S, L_t, rng, deadline)
            if S is None:
                continue
        cert = fastopt.certified(S)
        if cert is None:
            continue
        sq_dead = min(deadline, time.time() + 90)
        cert = fastopt.squeeze(cert[1], cert[0], rng, sq_dead)
        if cert[0] < L_cur - 1e-9 and (found is None or cert[0] < found[0]):
            chk = insert.certify(cert[1], cert[0])
            if chk is None:
                continue
            found = (chk[0], chk[1])
            print(f'n={n}: {L_cur:.6f} -> {found[0]:.6f} (strip c={c}, added {max(0, n - c)})', flush=True)
            with open(os.path.join(out_dir, f'n{n}.json'), 'w') as fh:
                json.dump({'L': found[0], 'squares': found[1].tolist()}, fh)
    print(f'n={n} tries={tried} result={"%.6f" % found[0] if found else None}', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0,
        float(sys.argv[5]) if len(sys.argv) > 5 else None)
