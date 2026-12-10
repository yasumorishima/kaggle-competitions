# own code (12-10): Givens-tree angle decomposition and rounding shared by chem_tree*.py
import numpy as np

def angles_for_tree(U, edges):
    """theta/pi per edge so that reconstruct_u_vectors(theta, edges) = U (rows unit norm)."""
    v = U.copy(); th = np.zeros((U.shape[0], len(edges)))
    for e in range(len(edges) - 1, -1, -1):
        p, c = edges[e]; t = np.arctan2(v[:, c], v[:, p])
        th[:, e] = t / np.pi; v[:, p] = np.hypot(v[:, p], v[:, c]); v[:, c] = 0.0
    sgn = np.sign(v[:, 0]); assert np.allclose(np.abs(v[:, 0]), 1, atol=1e-9)
    return th, sgn

def words_of(th, brot):
    return np.mod(np.rint(th * (1 << (brot - 1))).astype(np.int64), 1 << brot)

