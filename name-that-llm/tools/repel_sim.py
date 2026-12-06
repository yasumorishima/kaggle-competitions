# The 0.730 stack's Gaussian group head (gauss.py, weights 0.70 / 0.44) carries the "one passage per model per group"
# assumption twice: an injective mask for groups of <=3 and a "repel" term (+ sum_{j!=i} log(1 - q_j)) in its EM for larger
# groups. Own re-implementation of that repel step on our real OOF (BA 0.455), same scenarios as shift_sim.py, paired
# "repel on" vs "repel off" for the head alone and for the head at a blend share s (the head is ~8 % of the 0.730 blend).
# usage: python3 -I repel_sim.py <train.csv> <oof dir>
import sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shift_sim as S
def lsm(A): return A - np.logaddexp.reduce(A, 1, keepdims=True)
def repel(L, G, T=3.0, iters=5):
    out = lsm(L / T).copy()
    for g in np.unique(G):
        ii = np.nonzero(G == g)[0]
        if len(ii) < 2: continue
        L0 = lsm(L[ii] / T); q = np.exp(L0)
        for _ in range(iters):
            lo = np.log(np.clip(1 - q, 1e-6, None)); Lr = lsm(L0 + lo.sum(0)[None] - lo); q = np.exp(Lr)
        out[ii] = Lr
    return out
rng = np.random.default_rng(1)
for s_, r in ((0.0, 1), (0.5, 1), (0.0, 2), (0.0, 3), (0.5, 3)):
    res = {}
    for _ in range(100):
        idx, G, q = S.draw(rng, s_, r); yy = S.y[idx]; L = S.L[idx]
        R1 = repel(L, G); R0 = lsm(L / 3.0)
        for sh in (0.08, 0.2, 1.0):
            on = ((1 - sh) * L + sh * R1).argmax(1); off = ((1 - sh) * L + sh * R0).argmax(1)
            res.setdefault(sh, []).append(S.ba(off, yy) - S.ba(on, yy))
    for sh, v in res.items():
        v = np.array(v); print(f"sigma {s_} merge {r} share {sh:4.2f}  repel OFF - ON {v.mean():+.4f} [{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]", flush=True)
