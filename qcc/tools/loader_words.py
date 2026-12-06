# own code (12-04): recover the angle words that the 15 ANGLE_k loaders actually load, with the hosts'
# recover_words_from_circuits (the verifier's own contract), and save them as base.npz for trace.py-based tools
# (ang_lin.py, loader_xag.py). Rule (12-04): never use submission.npz['angle_words'] as the loader table --
# the frontier bundle's npz table differs from the loaded words on 1,246 entries (all don't-care: the rotation
# acts on a zero parent and child), which made ang_lin.py disagree on 76/4,876 lanes for k>=1.
# usage: python3.13 -I loader_words.py <host dir> <dir with angle_k_*.kmb and submission.npz> <out base.npz>
import sys, os, numpy as np
H, sub, outp = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers')]
import kickmix as km
from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
P = np.load(os.path.join(sub, 'submission.npz'))
A, NA = P['angle_words'].shape[0], P['tree_edges'].shape[0]
n = len([f for f in os.listdir(sub) if f.startswith('angle_k_') and f.endswith('.kmb')])
cs = [km.Circuit.from_file(os.path.join(sub, f'angle_k_{k}.kmb'), 'kmb') for k in range(n)]
w, lay, tof = recover_words_from_circuits(cs, num_vectors=A, num_angles=NA, seed=1)
d = P['angle_words'][:, :NA] != w
# don't-care map: an angle is free when its rotation acts on a zero parent and child (verifier's Givens order)
vec = np.zeros((A, NA + 1)); vec[:, 0] = 1; care = np.zeros((A, NA), bool)
for e, (p, c) in enumerate(P['tree_edges']):
    pv, cv = vec[:, p].copy(), vec[:, c].copy()
    care[:, e] = (np.abs(pv) > 1e-12) | (np.abs(cv) > 1e-12)
    th = np.pi * w[:, e] / 64; co, si = np.cos(th), np.sin(th)
    co[np.abs(co) < 1e-12] = 0; si[np.abs(si) < 1e-12] = 0
    vec[:, p] = co * pv - si * cv; vec[:, c] = si * pv + co * cv
print(f'toffoli (both passes) {tof}; npz table differs on {int(d.sum())} entries, of which on care entries: {int((d & care).sum())}; '
      f'don\'t-care entries {int((~care).sum())} of {care.size}')
assert not (d & care).any(), 'npz table and loaded words differ on an entry that matters'
np.savez(outp, words=w, brot=7, care=care)
