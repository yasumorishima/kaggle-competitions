# How likely is the observed within-TabPFN rank correlation (-0.90) if the CV differences were real?
# LB_v = a * (CV_v - mean) + eps_v, eps iid N(0, (sd_diff^2)/2) so that a version difference has SD sd_diff.
# a = 0.5 (obs half moves as the CV says, trial half unchanged) or 1.0 (trial half moves the same way).
import numpy as np
from scipy.stats import spearmanr
cv = dict(coxG=0.6454, coxN=0.6446, coxK=0.6478, coxL=0.6466, coxN2=0.6471, coxJ=0.6479, coxS=0.6493, coxM=0.6493)
lb = 'coxG coxN coxK coxL coxN2 coxJ coxS coxM'.split()
x = np.array([cv[k] for k in lb]); y = -np.arange(len(lb)); obs = spearmanr(x, y)[0]
rng = np.random.default_rng(0)
print('observed spearman', round(obs, 2))
for a in (0.5, 1.0):
    for sd in (0.002, 0.004, 0.0075):
        r = np.array([spearmanr(x, a * (x - x.mean()) + rng.normal(0, sd / np.sqrt(2), len(x)))[0] for _ in range(20000)])
        print(f'a={a} sd_diff={sd}: mean rho {r.mean():+.2f}  P(rho<=obs) {np.mean(r <= obs + 1e-9):.4f}')
# null: CV differences carry no LB signal at all
r0 = np.array([spearmanr(x, rng.normal(size=len(x)))[0] for _ in range(20000)]); print('null (no signal): P(rho<=obs)', round(np.mean(r0 <= obs + 1e-9), 4))
