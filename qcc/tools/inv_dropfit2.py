# own code (12-10): drop invsqrt rotations and refit the other rotation angles (min-max of |error|/tol over all x,
# cutting planes over the 3,133,452 x). Input: phase.npz (+ _err.npy) from the 12-01 phase.py / err.py.
# usage: python3 inv_dropfit2.py phase.npz i1[,i2..]
import sys, numpy as np
from fractions import Fraction
from scipy.optimize import linprog
d = np.load(sys.argv[1]); F = d['F']; ang = [Fraction(a) for a in d['ang']]
E = np.load(sys.argv[1].replace('.npz', '_err.npy')); e0, tol = E[0].astype(np.float64), E[1].astype(np.float64)
drop = [int(v) for v in sys.argv[2].split(',')]
def units(a):
    u = ((a.numerator << 64) // a.denominator + 1) >> 1; u &= (1 << 64) - 1
    return u - (1 << 64) if u >= 1 << 63 else u
e = e0.copy()
for i in drop: e -= F[i].astype(np.float64) * float(units(ang[i]))
free = [i for i, a in enumerate(ang) if (a * 4).denominator != 1 and i not in drop]; n = len(free)
S = 1e8
r0 = np.abs(e) / tol; act = set(np.argsort(r0)[-4000:].tolist())
for it in range(80):
    I = np.array(sorted(act)); Af = F[free][:, I].T.astype(np.float64); w = tol[I] / S
    # variables: delta (units/S) for each free angle, t ; minimize t ; |e/S + Af d| <= t w
    Aub = np.vstack([np.hstack([Af, -w[:, None]]), np.hstack([-Af, -w[:, None]])])
    bub = np.concatenate([-e[I] / S, e[I] / S]); c = np.zeros(n + 1); c[-1] = 1
    r = linprog(c, A_ub=Aub, b_ub=bub, bounds=[(-1e4, 1e4)] * n + [(0, None)], method='highs-ds')
    if r.x is None: print('LP status', r.status, r.message); break
    dl = r.x[:n] * S; e2 = e + (F[free].T.astype(np.float64) @ dl) if False else e + np.asarray(
        sum(F[j].astype(np.float64) * dl[k] for k, j in enumerate(free)))
    ratio = np.abs(e2) / tol; worst = ratio.max()
    if worst <= r.x[-1] * (1 + 1e-9) + 1e-12: break
    new = set(np.argsort(ratio)[-3000:].tolist()) - act
    if not new: break
    act |= new
m = (tol - np.abs(e2)).min()
print(f'drop {drop}: no-refit worst {r0.max():.4f}  refit worst {worst:.4f} (LP {r.x[-1]:.4f}, active {len(act)}, it {it})  margin {m:.4g}')
