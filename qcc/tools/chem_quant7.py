# own code: quantize continuous two-body vectors to brot-bit Givens words on the base tree, report e2/leff before and after
import sys, os, numpy as np
sys.path.insert(0, os.environ['QCC_VER'])
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
base, sol, brot = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = np.load(base); z = np.load(sol); edges = d['edges']; N = 76
U, w, W = z['U'], z['w'], z['W']; R, B, C = w.shape
def encode(V):
    V = V / np.linalg.norm(V, axis=1, keepdims=True); V = V.copy(); th = np.zeros((len(V), N - 1))
    for t in range(N - 2, -1, -1):
        p, c = edges[t]
        th[:, t] = np.arctan2(V[:, c], V[:, p]); V[:, p] = np.hypot(V[:, p], V[:, c]); V[:, c] = 0
    return th
th = encode(U.reshape(R * B, N))
sc = 1 << (brot - 1)
words = np.mod(np.rint(th / np.pi * sc).astype(np.int64), 1 << brot)
Uq = reconstruct_u_vectors(words / sc, edges).reshape(R, B, N)
Ur = reconstruct_u_vectors(th / np.pi, edges).reshape(R, B, N)
Un = U / np.linalg.norm(U, axis=2, keepdims=True)
print('roundtrip err', np.abs(Ur - Un).max(), 'mean |dq| per vec', np.linalg.norm(Uq - Un, axis=2).mean())
np.savez(sol.replace('.npz', f'_q{brot}.npz'), U=Uq, w=w, W=W)
