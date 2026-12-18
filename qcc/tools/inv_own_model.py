"""(own, invsqrt I-own v0) Exact fixed-point model of our own invsqrt design, from the problem statement only.

Design (100% our code; no public circuit is read or used):
  1. s = number of leading zero bit pairs of the 22-bit x;  M = x << 2s  in [2^20, 2^22),  m = M / 2^20 in [1, 4).
     1/sqrt(x) = 2^(s-10) / sqrt(m).
  2. seed y0 = T0[top K bits of M]  (a QROM of 3*2^(K-2) words, b0 fraction bits, value chosen to minimise the
     worst relative error of 1/sqrt over the cell after the Newton steps are applied (here: the cell's geometric mid)).
  3. Newton steps  y <- y (3 - m y^2) / 2,  each product truncated (floor) to the next register's width
     (b_sq for y^2, b_p for m*y^2, b_out for the new y).
  4. phase = y_final * 2^(s-10) turns.
Reports the worst relative error over every x in [1, max_x] against 2^-24 (the verifier's tol / target).
usage: python3 -I inv_own_model.py K b0 [b_sq b_p b_out]...   (one triple per Newton step)
"""
import sys
import numpy as np

MAXX = 3 * (2**10 - 2)**2
K, B0 = int(sys.argv[1]), int(sys.argv[2])
steps = [tuple(map(int, sys.argv[i:i + 3])) for i in range(3, len(sys.argv), 3)]

x = np.arange(1, MAXX + 1, dtype=np.int64)
bl = np.floor(np.log2(x)).astype(np.int64)          # bit length - 1 (exact for these sizes)
s = (21 - bl) // 2
M = x << (2 * s)
assert M.min() >= 1 << 20 and M.max() < 1 << 22

def sh(v, k):                                       # floor(v / 2^k) for k >= 0, exact v * 2^-k otherwise
    return v >> k if k >= 0 else v << (-k)

# seed table on the top K bits of M
idx = M >> (22 - K)
lo = idx << (22 - K); hi = (idx + 1) << (22 - K)
mid = np.sqrt(lo.astype(np.float64) * hi) / 2**20
y = np.floor(2**B0 / np.sqrt(mid) + 0.5).astype(np.int64)
fb = B0
for b_sq, b_p, b_out in steps:
    assert 22 + b_sq < 63 and fb + b_p + 2 < 63
    sq = sh(y * y, 2 * fb - b_sq)                   # y^2 with b_sq fraction bits
    p = sh(M * sq, 20 + b_sq - b_p)                 # m y^2 with b_p fraction bits
    c = (3 << b_p) - p                              # 3 - m y^2
    y = sh(y * c, fb + b_p + 1 - b_out)             # y (3 - m y^2) / 2 with b_out fraction bits
    fb = b_out
yf = np.array(y, dtype=np.float64) / 2**fb
rel = yf * np.sqrt(M / 2**20) - 1.0
w = np.abs(rel).max()
print(f'K={K} b0={B0} steps={steps}: worst rel err {w:.3e} = 2^{np.log2(w):.2f}  (limit 2^-24 = 5.96e-08),'
      f' table words {3 << (K - 2)}')
