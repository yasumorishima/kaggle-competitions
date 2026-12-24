"""(own, invsqrt I-own v2) Exact fixed-point model of the centred, signed-digit Horner (100% our code; from the
problem statement and our own v1 model inv_own_horner.py; no public circuit or code is read or used).

Change against v1: the polynomial of each cell is expanded around the cell centre, u = t - (2^nt - 1)/2, and
u = sum_i d_i 2^(i-1) with d_i = 2 t_i - 1 = +-1.  So every Horner row is an *uncontrolled* add or subtract of a
shifted copy of R_(k+1), the sign picked by t_i:
        R_k = C_k[a] + sum_i (-d_i) * floor(R_(k+1) * 2^-(sh_i + 1)),   sh_i = 20 + F_(k+1) - F_k - i
In the circuit "if t_i: R -= A else R += A" is  CX(t_i -> R); R += A; CX(t_i -> R)  (R - A = ~(~R + A)), so a row
costs one plain adder instead of a controlled one.
usage: python3 -I inv_own_pm.py K p F_p ... F_0 [lowcut]
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inv_own_horner as HM


def fit_tables(K, p, F):
    nt = 22 - K
    cells = np.arange(1 << (K - 2), 1 << K)
    C = np.zeros((p + 1, 1 << K), dtype=np.int64)
    w = 2.0**(nt - 20)
    tc = ((1 << nt) - 1) / 2.0 * 2.0**-20                      # cell centre offset in m units
    nodes = (1 - np.cos((2 * np.arange(4 * (p + 1)) + 1) * np.pi / (8 * (p + 1)))) / 2 * w
    for a in cells:
        g = 1 / np.sqrt(a * w + nodes)
        co = np.polynomial.polynomial.polyfit(nodes - tc, g, p)   # in u (m units)
        for k in range(p + 1):
            v = co[k] * (-1)**k
            assert v > 0, (a, k, co)
            C[k, a] = int(round(v * 2**F[k]))
    return C


def rows(K, p, F, k):
    """(i, shift) of the useful rows of level k (shift = sh_i + 1 >= 0 means R >> shift)."""
    out = []
    for i in range(22 - K):
        sh = 20 + F[k + 1] - F[k] - i + 1
        out.append((i, sh))
    return out


def horner(K, p, F, C, M, want_levels=False):
    nt = 22 - K
    a = M >> nt
    t = M & ((1 << nt) - 1)
    R = C[p][a].copy(); levels = {p: R}
    for k in range(p - 1, -1, -1):
        acc = C[k][a].copy()
        for i, sh in rows(K, p, F, k):
            if sh >= 63:
                continue
            part = (R >> sh) if sh >= 0 else (R << -sh)
            ti = (t >> i) & 1
            acc += np.where(ti == 1, -part, part)
        assert acc.min() >= 0 and acc.max() < (1 << (F[k] + 2)), (k, acc.min(), acc.max())
        R = acc; levels[k] = R
    return levels if want_levels else R


def use():
    """route inv_own_horner's recenter/check through this Horner."""
    HM.horner = lambda K, p, F, C, M: horner(K, p, F, C, M)


if __name__ == '__main__':
    use()
    K, p = int(sys.argv[1]), int(sys.argv[2])
    F = list(map(int, sys.argv[3:4 + p]))[::-1]
    lowcut = int(sys.argv[4 + p]) if len(sys.argv) > 4 + p else F[0] + 10
    C = HM.recenter(K, p, F, fit_tables(K, p, F))
    r = HM.check(K, p, F, C, lowcut)
    print(f'pm K={K} p={p} F(p..0)={F[::-1]} lowcut={lowcut}: worst {r["worst"]:.4f} at x={r["worst_x"]},'
          f' margin {r["margin"]:.3e}, rot {r["n_rot"]} (+{r["n_t"]} T), eps {r["eps"]:.3e}, C_rot {r["c_rot"]:.1f}')
