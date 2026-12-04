# own code (12-04, kaggle-notes #23): the persistent register features of the 15 ANGLE_k loaders and the free sign bit.
# (1) For every loader k, the register combinations r (over the 35 word bits) whose value is the same before and after
#     the loader up to an affine function of the address, i.e. r.(b_{k-1} xor b_k) affine: such an r is a pass-invariant
#     feature that loader k reads for free. Prints each and the address monomial it equals.
# (2) The only sign-free entry is the top bit of angle 0 (batch 0, word 0) on every address. Rebuilds loader 0 with that
#     bit set differently (drop 'CX q47 q17': bit6 = bit5 instead of bit5 xor a0a1, a valid global-sign choice) and
#     recovers the words with the hosts' recover_words_from_circuits: if the frontier already spends the bit, the
#     later loaders read the wrong feature and the recovered words change.
# 12-04 result: every word j keeps b5 xor b6 = a0a1, a0a2, a1a2, a0a3, a1a3 in all 15 batches (5 free ANDs per loader
# k>=1); the free bit carries a0a1 into loader 1, it costs loader 0 nothing (q47 = a0a1 is a feature there anyway),
# and the F=0 variant changes 21,310 recovered entries (angles 5..74). So the free bit has no unused slack.
# usage: python3.13 -I loader_persist.py <host dir> <dir with a{k}.kmx> <base.npz from loader_words.py> <scratch dir>
import sys, os, itertools, numpy as np
H, LK, base, scr = sys.argv[1:5]
d = np.load(base); w = d['words'].astype(np.int64); A, NA = w.shape; J = 5; brot = 7; nb = NA // J
a = np.arange(A); aff = np.stack([np.ones(A, np.int64)] + [(a >> i) & 1 for i in range(11)], 1)
def bits(k): return np.zeros((A, 35), np.int64) if k < 0 else np.stack([(w[:, J * k + j] >> i) & 1 for j in range(J) for i in range(brot)], 1)
def null_right(M):   # all x with M x = 0 over GF(2) (M is A x n), returned as rows
    M = M.copy() % 2; n = M.shape[1]; aug = np.concatenate([M.T, np.eye(n, dtype=np.int64)], 1); r = 0
    for c in range(M.shape[0]):
        p = [i for i in range(r, n) if aug[i, c]]
        if not p: continue
        aug[[r, p[0]]] = aug[[p[0], r]]
        for i in range(n):
            if i != r and aug[i, c]: aug[i] ^= aug[r]
        r += 1
    return aug[r:, M.shape[0]:]
mono = {f'a{x}a{y}': ((a >> x) & (a >> y)) & 1 for x, y in itertools.combinations(range(11), 2)}
for k in range(nb):
    N = null_right(np.concatenate([bits(k - 1) ^ bits(k), aff], 1))[:, :35]
    feats = []
    for row in N:
        f = (bits(k) @ row) % 2; nm = [m for m, v in mono.items() if np.array_equal(v, f)]
        feats.append(('+'.join(f'w{i // 7}.b{i % 7}' for i in np.flatnonzero(row)), nm[0] if nm else '?'))
    print(f'k {k}: pass-invariant register features {len(N)}', feats)
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers')]
import kickmix as km
from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
s = open(os.path.join(LK, 'a0.kmx')).read(); assert s.count('CX q47 q17\n') == 1
alt = os.path.join(scr, 'a0_F0.kmx'); open(alt, 'w').write(s.replace('CX q47 q17\n', ''))
for name, f0 in [('frontier', os.path.join(LK, 'a0.kmx')), ('angle-0 top bit = bit5 (F=0)', alt)]:
    cs = [km.Circuit.from_file(f0, 'kmx')] + [km.Circuit.from_file(os.path.join(LK, f'a{k}.kmx'), 'kmx') for k in range(1, nb)]
    rw, lay, t = recover_words_from_circuits(cs, num_vectors=A, num_angles=NA, seed=1)
    diff = rw != w
    print(f'{name}: toffoli (both passes) {t}, recovered entries that differ from the frontier words {int(diff.sum())}, '
          f'angles {np.flatnonzero(diff.any(0)).tolist()[:6]}...')
