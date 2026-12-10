# own code (12-10, Givens-tree gate, part 2): Hamiltonian-free comparison of trees by the vector error of plain
# rounding. Vectors: the decoded submitted rows, rotated by one fixed random orthogonal matrix near identity (breaks
# the alignment of the submitted words with the submitted tree's lattice, keeps the statistics).
# Reports RMS ||u - decode(round(theta))|| per tree at brot 7 and 6. A tree can only pay for brot 6 if its error is
# <= 1/2 of the submitted tree's.  usage: python3 -I chem_tree_verr.py <verifiers dir> <dfthcsos dir> [n_random] [eps]
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys.argv[1])
from scipy.linalg import expm
import importlib.util
spec = importlib.util.spec_from_file_location('dm', sys.argv[1] + '/dfthcsos/scoreinfra/dfthc_math.py')
dm = importlib.util.module_from_spec(spec); spec.loader.exec_module(dm)
from chem_tree_core import angles_for_tree, words_of
d = np.load(sys.argv[2] + '/submission.npz'); w0, E0 = d['angle_words'], d['tree_edges']
nrand = int(sys.argv[3]) if len(sys.argv) > 3 else 40; eps = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
U0 = dm.reconstruct_u_vectors(w0 / 64, E0); N = U0.shape[1]; rng = np.random.default_rng(7)
A = rng.normal(size=(N, N)); A = (A - A.T) / np.sqrt(N); Q = expm(eps * A); U = U0 @ Q
def verr(edges, brot):
    th, sgn = angles_for_tree(U, edges); Ud = dm.reconstruct_u_vectors(words_of(th, brot) / (1 << (brot - 1)), edges)
    return float(np.sqrt(np.mean(np.sum((Ud * sgn[:, None] - U) ** 2, axis=1))))
mag = np.abs(U).mean(0); order = [0] + [int(i) for i in np.argsort(-mag) if i != 0]
trees = {'submitted': E0, 'chain|u|': np.array([[order[i], order[i + 1]] for i in range(N - 1)]),
         'star0': np.array([[0, order[i]] for i in range(1, N)]),
         'binary|u|': np.array([[order[(i - 1) // 2], order[i]] for i in range(1, N)])}
for t in range(nrand):
    perm = [0] + list(rng.permutation(np.arange(1, N)))
    trees[f'random{t}'] = np.array([[perm[rng.integers(0, i)], perm[i]] for i in range(1, N)])
res = {k: (verr(e, 7), verr(e, 6)) for k, e in trees.items()}
s7 = res['submitted'][0]
for k, (a, b) in sorted(res.items(), key=lambda kv: kv[1][0]):
    print(f'{k:12s} rms vector error brot7 {a:.5f} ({a / s7:.3f} x submitted)  brot6 {b:.5f} ({b / s7:.3f} x)')
