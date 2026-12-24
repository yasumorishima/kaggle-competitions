"""(own, invsqrt I-own v3) Non-uniform cells for the centred signed-digit Horner (100% our code).

The approximation error of a degree-p cell polynomial scales like |g^(p+1)/g| h^(p+1) ~ m^-(p+1) h^(p+1), so cells
in m in [2,4) can be twice as wide as cells in [1,2) for the same error.  Cells:
    M <  2^21 (m in [1,2)):  cell = M >> 13           (128 cells of width 2^13)  ids 128..255
    M >= 2^21 (m in [2,4)):  cell = (M >> 14) + 128   (128 cells of width 2^14)  ids 256..383
256 table words instead of 384.  The Horner always runs over the low 14 bits t' of M with the centred
u' = t' - (2^14 - 1)/2; for a [1,2) cell bit 13 is part of the cell and the polynomial is fitted over that half.
Same rows / registers as inv_own_pm with K = 8 (14 row bits).
usage: python3 -I inv_own_nu.py p F_p .. F_0 lowcut
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inv_own_horner as HM
import inv_own_pm as PM

KR = 8                 # row structure: 14 row bits
NT = 22 - KR
NCELL = 384
CELLS = np.arange(128, 384)


def cell_of(M):
    return np.where(M < (1 << 21), M >> 13, (M >> 14) + 128)


def cell_range(c):
    """(first M, number of M) of cell c."""
    if c < 256:
        return c << 13, 1 << 13
    return (c - 128) << 14, 1 << 14


def fit_tables(p, F):
    C = np.zeros((p + 1, NCELL), dtype=np.int64)
    tc = ((1 << NT) - 1) / 2.0
    for c in CELLS:
        m0, n = cell_range(c)
        tlo = m0 & ((1 << NT) - 1)                       # t' of the first M of the cell
        k = np.arange(4 * (p + 1))
        nodes = tlo + (1 - np.cos((2 * k + 1) * np.pi / (8 * (p + 1)))) / 2 * n
        Mn = (m0 - tlo) + nodes
        g = 1 / np.sqrt(Mn / 2.0**20)
        co = np.polynomial.polynomial.polyfit((nodes - tc) * 2.0**-20, g, p)
        for j in range(p + 1):
            v = co[j] * (-1)**j
            assert v > 0, (c, j, co)
            C[j, c] = int(round(v * 2**F[j]))
    return C


def horner(p, F, C, M, want_levels=False):
    a = cell_of(M)
    t = M & ((1 << NT) - 1)
    R = C[p][a].copy(); levels = {p: R}
    for k in range(p - 1, -1, -1):
        acc = C[k][a].copy()
        for i, sh in PM.rows(KR, p, F, k):
            if sh >= 63: continue
            part = (R >> sh) if sh >= 0 else (R << -sh)
            acc += np.where(((t >> i) & 1) == 1, -part, part)
        assert acc.min() >= 0 and acc.max() < (1 << (F[k] + 2)), (k, acc.min(), acc.max())
        R = acc; levels[k] = R
    return levels if want_levels else R


def recenter(p, F, C):
    M = np.arange(1 << 20, 1 << 22, dtype=np.int64)
    R0 = horner(p, F, C, M)
    rel = R0 / 2.0**F[0] * np.sqrt(M / 2.0**20) - 1.0
    a = cell_of(M)
    lo = np.full(NCELL, np.inf); hi = np.full(NCELL, -np.inf)
    np.minimum.at(lo, a, rel); np.maximum.at(hi, a, rel)
    C = C.copy()
    gmid = np.array([1 / np.sqrt((cell_range(c)[0] + cell_range(c)[1] / 2) / 2.0**20) for c in CELLS])
    C[0, CELLS] -= np.round((lo[CELLS] + hi[CELLS]) / 2 * gmid * 2**F[0]).astype(np.int64)
    return C


def use():
    HM.horner = lambda K, p, F, C, M: horner(p, F, C, M)


if __name__ == '__main__':
    use()
    p = int(sys.argv[1]); F = list(map(int, sys.argv[2:3 + p]))[::-1]; lc = int(sys.argv[3 + p])
    C = recenter(p, F, fit_tables(p, F))
    r = HM.check(KR, p, F, C, lc)
    print(f'nu p={p} F={F[::-1]} lc={lc}: worst {r["worst"]:.4f} at x={r["worst_x"]}, rot {r["n_rot"]}, C_rot {r["c_rot"]:.1f}')
