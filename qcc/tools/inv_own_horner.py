"""(own, invsqrt I-own v1) Exact fixed-point model of a piecewise-polynomial (Horner) invsqrt, from the problem
statement only (100% our code; no public circuit or public code is read or used).

Pipeline (the circuit in inv_own_build.py follows it bit for bit):
  1. normalise: s = leading zero bit pairs of the 22-bit x, M = x << 2s in [2^20, 2^22); 1/sqrt(x) = 2^(s-10)/sqrt(M/2^20).
  2. cell a = top K bits of M (a in [2^(K-2), 2^K)), t = low 22-K bits of M (unsigned offset from the cell's left edge).
  3. Horner with alternating signs, all registers unsigned:
        R_p = C_p[a];  R_k = C_k[a] - sum_i t_i * floor(R_(k+1) * 2^(i-20) * 2^(F_k - F_(k+1)))   (k = p-1 .. 0)
     i.e. one controlled subtraction of a shifted copy of R_(k+1) per bit t_i (bits whose shift drops everything are
     skipped, which is the truncated multiplier).  R_0 / 2^F_0 ~ 1/sqrt(M/2^20).
  4. phase = R_0 * 2^(s-10-F_0) turns: R_0 is shifted left by s in an (F_0+11)-bit register and every bit p whose
     weight 2^(p-F_0-10) is in (2^-cut_bits_from_top ...) gets one Z_POW; bits below 2^-LOWCUT are not phased.
Checks every x in [1, max_x] against the verifier's rule |err| <= tol(x) = 2^-24/sqrt(x) and reports the verifier's
eps and rotation T count for the resulting minimum margin.
usage: python3 -I inv_own_horner.py K p F_p ... F_0 [lowcut]
"""
import sys, math
import numpy as np

MAXX = 3 * (2**10 - 2)**2


def fit_tables(K, p, F, center=True):
    """C[k][a] integer coefficients (F[k] fraction bits) for every cell a in [2^(K-2), 2^K)."""
    nt = 22 - K
    cells = np.arange(1 << (K - 2), 1 << K)
    C = np.zeros((p + 1, 1 << K), dtype=np.int64)
    w = 2.0**(nt - 20)                                   # cell width in m units
    nodes = (1 - np.cos((2 * np.arange(4 * (p + 1)) + 1) * np.pi / (8 * (p + 1)))) / 2 * w
    for a in cells:
        m0 = a * w
        g = 1 / np.sqrt(m0 + nodes)
        co = np.polynomial.polynomial.polyfit(nodes, g, p)       # g ~ sum co[k] u^k, u = t*2^-20
        for k in range(p + 1):
            v = co[k] * (-1)**k
            assert v > 0, (a, k, co)
            C[k, a] = int(round(v * 2**F[k]))
    return C


def horner(K, p, F, C, M):
    nt = 22 - K
    a = M >> nt
    t = M & ((1 << nt) - 1)
    R = C[p][a].copy()
    for k in range(p - 1, -1, -1):
        acc = C[k][a].copy()
        for i in range(nt):
            sh = 20 + F[k + 1] - F[k] - i                        # floor(R * 2^-sh)
            if sh >= 63:
                continue
            part = (R >> sh) if sh >= 0 else (R << -sh)
            acc -= ((t >> i) & 1) * part
        assert acc.min() >= 0 and acc.max() < (1 << (F[k] + 2)), (k, acc.min(), acc.max())
        R = acc
    return R


def recenter(K, p, F, C):
    """shift C_0 per cell so the cell's relative error range is centred (table-only change, free in the circuit)."""
    nt = 22 - K
    M = np.arange(1 << 20, 1 << 22, dtype=np.int64)
    R0 = horner(K, p, F, C, M)
    rel = R0 / 2.0**F[0] * np.sqrt(M / 2.0**20) - 1.0
    a = M >> nt
    lo = np.full(1 << K, np.inf); hi = np.full(1 << K, -np.inf)
    np.minimum.at(lo, a, rel); np.maximum.at(hi, a, rel)
    cells = np.arange(1 << (K - 2), 1 << K)
    g_mid = 1 / np.sqrt((cells + 0.5) * 2.0**(nt - 20))
    C = C.copy()
    C[0, cells] -= np.round((lo[cells] + hi[cells]) / 2 * g_mid * 2**F[0]).astype(np.int64)
    return C


def check(K, p, F, C, lowcut):
    """exact check over every x; returns dict with worst |err|/tol, min margin (turns), n_rot, eps, C_rot."""
    x = np.arange(1, MAXX + 1, dtype=np.int64)
    bl = np.floor(np.log2(x)).astype(np.int64)
    s = (21 - bl) // 2
    M = x << (2 * s)
    R0 = horner(K, p, F, C, M)
    W = F[0] + 11                                        # shifted register width; bit q has weight 2^(q-F0-10)
    Y = R0 << s                                          # absolute value * 2^(F0+10)
    assert Y.max() < (1 << W)
    drop = F[0] + 10 - lowcut                            # bits q < drop are not phased
    if drop > 0:
        Y = (Y >> drop) << drop
    # phase in units of 2^-64 turns, exact integers via Python for the reference
    ref_r = np.array([math.isqrt((1 << 130) // int(v)) for v in x], dtype=object)
    target = np.array([(int(r) + 1) >> 1 for r in ref_r], dtype=object)
    tol = np.array([int(r) >> 25 for r in ref_r], dtype=object)
    sh = 64 - (F[0] + 10)
    theta = [int(v) << sh for v in Y.tolist()]
    err = np.array([th - tg for th, tg in zip(theta, target.tolist())], dtype=object)
    used = np.abs(err)
    ratio = np.array([float(u) / float(t) for u, t in zip(used.tolist(), tol.tolist())])
    margin = min(int(t) - int(u) for t, u in zip(tol.tolist(), used.tolist()))
    qmin = max(drop, 0)
    n_rot = sum(1 for q in range(qmin, W) if (F[0] + 10 - q) >= 4)   # weight 2^-k with k >= 4 -> rotation
    n_t = sum(1 for q in range(qmin, W) if (F[0] + 10 - q) == 3)
    eps = math.pi * margin / 2**64 / n_rot if margin > 0 else float('nan')
    trot = 0.56 * math.log2(1 / eps) + 5.3 if margin > 0 else float('nan')
    return dict(worst=ratio.max(), worst_x=int(x[ratio.argmax()]), margin=margin / 2**64, n_rot=n_rot, n_t=n_t,
                eps=eps, t_per_rot=trot, c_rot=(n_rot * trot + n_t) / 4)


if __name__ == '__main__':
    K, p = int(sys.argv[1]), int(sys.argv[2])
    F = list(map(int, sys.argv[3:4 + p]))[::-1]          # given as F_p ... F_0 -> F[k]
    lowcut = int(sys.argv[4 + p]) if len(sys.argv) > 4 + p else F[0] + 10
    C = recenter(K, p, F, fit_tables(K, p, F))
    r = check(K, p, F, C, lowcut)
    print(f'K={K} p={p} F(p..0)={F[::-1]} lowcut={lowcut}: worst |err|/tol {r["worst"]:.4f} at x={r["worst_x"]},'
          f' min margin {r["margin"]:.3e} turns, rotations {r["n_rot"]} (+{r["n_t"]} T), eps {r["eps"]:.3e},'
          f' T/rot {r["t_per_rot"]:.2f}, C_rot {r["c_rot"]:.1f}')
