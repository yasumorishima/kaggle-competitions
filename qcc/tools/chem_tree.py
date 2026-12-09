# own code (12-10, Givens-tree gate): how much the Givens tree changes the rounding error of the angle words.
# Targets: the vectors decoded from the submitted words on the submitted tree (exactly what passes today).
# For a tree, decompose each target vector into angles (reverse sweep, the child zeroed at its edge), round to
# brot bits, decode with the organizer's evaluate_words, and report error_1, error_2, lambda_eff, E_gap.
# A tree only helps if it leaves real slack at brot 7 (room for cheaper words) or passes at brot 6.
# usage: python3 -I chem_tree.py <host verifiers dir> <dfthcsos dir with submission.npz> [n_random_trees] [float]
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1].rstrip("/").rsplit("/", 1)[0] + "/kickmix")
from dfthcsos import verify as V
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

from chem_tree_core import angles_for_tree, words_of

def main():
    sub = sys.argv[2]; nrand = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    d = np.load(sub + '/submission.npz'); inputs = V.load_inputs(sub + '/submission.npz')
    w0, E0 = d['angle_words'], d['tree_edges']; brot0 = 7
    m = V.evaluate_words(inputs, w0, E0, brot0)
    print('submitted words', {k: round(float(m[k]), 6) for k in ('error_1', 'error_2', 'lambda_eff', 'E_gap')}, flush=True)
    U = reconstruct_u_vectors(w0 / (1 << (brot0 - 1)), E0)
    if len(sys.argv) > 4 and sys.argv[4] == 'float':   # two-body rows from the unrounded factorization U
        Uf = np.asarray(d['U'], dtype=np.float64).reshape(-1, U.shape[1]); Uf /= np.linalg.norm(Uf, axis=1, keepdims=True)
        U = np.vstack([U[:U.shape[1]], Uf]); print('targets: one-body decoded rows + unrounded two-body U', flush=True)
    N = U.shape[1]; rng = np.random.default_rng(5)
    def run(name, edges):
        th, sgn = angles_for_tree(U, edges)
        Us = U * sgn[:, None]   # a global sign per row is free (rows enter only as outer products / overlaps)
        for brot in (7, 6):
            r = V.evaluate_words(inputs, words_of(th, brot), edges, brot)
            print(f'{name:14s} brot {brot}: e1 {r["error_1"]:.5f} e2 {r["error_2"]:.5f} lambda_eff {r["lambda_eff"]:.4f} '
                  f'E_gap {r["E_gap"]:.4f}', flush=True)
    run('submitted', E0)
    # chain and star orders by mean |u|, and random trees rooted at 0 (parent before child)
    mag = np.abs(U).mean(0); order = [0] + [int(i) for i in np.argsort(-mag) if i != 0]
    run('chain|u|', np.array([[order[i], order[i + 1]] for i in range(N - 1)]))
    run('star0', np.array([[0, order[i]] for i in range(1, N)]))
    # balanced binary tree in |u| order (parent before child)
    run('binary|u|', np.array([[order[(i - 1) // 2], order[i]] for i in range(1, N)]))
    for t in range(nrand):
        perm = [0] + list(rng.permutation(np.arange(1, N)))
        ed = [[perm[rng.integers(0, i)], perm[i]] for i in range(1, N)]
        run(f'random{t}', np.array(ed))

if __name__ == '__main__':
    main()
