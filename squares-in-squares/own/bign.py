"""Large-n cycle step (own code, 2026-12-19): edge strips + insert-and-relax.

For one n: pick a side L_t a little below our current L(n), build the best
edge-strip packing (own/strip.py) at L_t, and if it holds c < n squares try
to add the missing n-c squares one at a time with own/insert.py (local relax
around holes, everything else fixed).  A packing with n squares that our own
checker certifies and whose side beats the current table is written to
OUT_DIR/n{n}.json (same format as data/opt).

Usage: python3 bign.py OUT_DIR N SECONDS [SEED] [L_CUR]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import insert  # noqa: E402
import strip  # noqa: E402

MAXJ = 8   # most squares to insert


def chain(S, L_t, need, rng, deadline):
    """Insert `need` squares at side L_t (+tiny slack); returns squares or None."""
    Lt = L_t + 1e-5
    S = np.array(S, float)
    S[:, :2] *= Lt / L_t
    for _ in range(need):
        hs = insert.holes(S, Lt, k=12)
        ok = False
        for p in hs:
            for rf in (3.5, 4.5, 5.5):
                for _t in range(2):
                    if time.time() > deadline:
                        return None
                    S2, e = insert.local_relax(S, Lt, p + rng.normal(0, 0.2, 2),
                                               rng.uniform(0, math.pi / 2), rfree=rf,
                                               rring=rf + 1.5, maxiter=8000)
                    if e < 1e-12 and insert.certify(S2, Lt) is not None:
                        S = S2
                        ok = True
                        break
                if ok:
                    break
            if ok:
                break
        if not ok:
            return None
    return S


def run(out_dir, n, seconds, seed, L_cur=None):
    rng = np.random.default_rng(seed)
    if L_cur is None:
        best, _ = build.make_table(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'opt'),
                                   log=lambda *a: None)
        L_cur = best[n][0]
    deadline = time.time() + seconds
    found = None
    tried = 0
    while time.time() < deadline:
        tried += 1
        d = rng.choice([0.0005, 0.002, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08])
        L_t = L_cur - d - rng.uniform(0, 0.0005)
        if found is not None:
            L_t = found[0] - rng.choice([0.0003, 0.001, 0.003, 0.01, 0.03])
        c, rec = strip.count_L(L_t)
        if rec is None or c < n - MAXJ:
            continue
        L_t, sq = strip.build(rec)
        S = np.array(sq, float)
        if c >= n:
            S = S[:n]
        else:
            S = chain(S, L_t, n - c, rng, deadline)
            if S is None:
                continue
            S = S[:n]
        cert = insert.certify(S, L_t)
        if cert is not None and cert[0] < L_cur - 1e-9 and (found is None or cert[0] < found[0]):
            found = cert
            print(f'n={n}: {L_cur:.6f} -> {cert[0]:.6f} (strip c={c}, inserted {max(0, n - c)})', flush=True)
            # write at once (a killed run keeps what it found)
            with open(os.path.join(out_dir, f'n{n}.json'), 'w') as fh:
                json.dump({'L': found[0], 'squares': found[1].tolist()}, fh)
    print(f'n={n} tries={tried} result={"%.6f" % found[0] if found else None}', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0,
        float(sys.argv[5]) if len(sys.argv) > 5 else None)
