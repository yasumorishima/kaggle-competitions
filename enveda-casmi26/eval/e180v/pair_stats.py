"""Paired arms on val_ranks.csv (0 = not in top 25). usage: pair_stats.py val_ranks.csv [COL_A COL_B]
(default val_armA_fw vs val_armB_fwfc; e180p parts e.g. val_p_as355_base val_p_as355_fclc)."""
import sys
from math import comb
import numpy as np
import pandas as pd

rk = pd.read_csv(sys.argv[1])
ca, cb = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ('val_armA_fw', 'val_armB_fwfc')
print(f'A = {ca} | B = {cb}')
A, B = rk[ca].values, rk[cb].values
n = len(A)
rr = lambda x: np.where(x > 0, 1.0 / np.maximum(x, 1), 0.0)
w, l = int(((B == 1) & (A != 1)).sum()), int(((A == 1) & (B != 1)).sum())
d1 = (B == 1).astype(float) - (A == 1).astype(float)
dm = rr(B) - rr(A)
rng = np.random.default_rng(0)
idx = rng.integers(0, n, (20000, n))
bt1, btm = d1[idx].sum(1), dm[idx].mean(1)
k = w + l
p = sum(comb(k, i) for i in range(0, min(w, l) + 1)) / 2 ** k * 2 if k else 1.0
print(f'n {n} | top1 A {int((A == 1).sum())} B {int((B == 1).sum())} | MRR A {rr(A).mean():.4f} B {rr(B).mean():.4f}')
print(f'top-1: B wins {w} losses {l} net {w - l:+d} (95% bootstrap [{np.percentile(bt1, 2.5):+.0f}, {np.percentile(bt1, 97.5):+.0f}]), sign test p {min(p, 1):.3f}')
print(f'MRR diff {dm.mean():+.4f} (95% [{np.percentile(btm, 2.5):+.4f}, {np.percentile(btm, 97.5):+.4f}]) | rank changed {int((A != B).sum())}')
print(f'LB units (x0.0025 per molecule of 400 / MRR on 400): net top-1 {0.0025 * (w - l) * 400 / n:+.4f}, MRR {dm.mean():+.4f}')
