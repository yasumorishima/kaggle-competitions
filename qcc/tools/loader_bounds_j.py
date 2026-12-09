# own code (12-10, kaggle-notes #37): the counting bound of loader_bounds.py (W = 16 type: separable bank x low,
# r >= v z nx / ((z-1) + 2(nx-2) + 2v), plus L1 = bank decoder + low decoder - gauge), computed straight from the
# loaded words (base.npz from loader_words.py) for any loader width J, so that J = 5 (15 loaders, check against the
# circuit-based loader_bounds.py) and J = 6 (13 loaders, last batch 3 words) can be compared with one tool.
# delta of loader k, register j, bit i = bit i of (w[:, J k + j] xor w[:, J (k-1) + j]) (missing words = 0).
# last=zero : a short last batch clears the unused registers (delta = previous word);
# last=keep : the unused registers keep the previous words (delta 0; needs the last rotation step to skip them).
# usage: python3 -I loader_bounds_j.py <base.npz> <J> [zero|keep]
import sys, math, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import Span
B = np.load(sys.argv[1]); w = B['words'].astype(np.int64); brot = int(B['brot']); A, NA = w.shape
J = int(sys.argv[2]); mode = sys.argv[3] if len(sys.argv) > 3 else 'zero'
nL = -(-NA // J)
def iv(M): return int(''.join(map(str, np.asarray(M, np.uint8).reshape(-1).tolist())), 2)
def col(k, j):
    c = J * k + j
    return w[:, c] if 0 <= k and c < NA else np.zeros(A, np.int64)
ad = np.arange(A); lin = Span(); [lin.add(iv((np.arange(16) >> i) & 1)) for i in range(4)]; lin.add(iv(np.ones(16, np.uint8)))
tot = {}
for k in range(nL):
    js = [j for j in range(J) if not (mode == 'keep' and J * k + j >= NA)]
    D = np.array([((col(k, j) ^ col(k - 1, j)) >> i) & 1 for j in js for i in range(brot)], np.uint8)
    gauge = Span()
    for j in js:
        p, n = col(k - 1, j), col(k, j); bp, bn = ((p >> 5) ^ (p >> 6)) & 1, ((n >> 5) ^ (n >> 6)) & 1
        if (bp == bn).all() and all(len(set(bp[(ad & 15) == x])) == 1 for x in range(16)): gauge.add(iv(bp[:16]))
    L = lin.copy(); ng = sum(L.add(v) for h, (v, c) in list(gauge.piv.items()))
    out = [f'k{k:2d} rows {len(D):2d} gauge {ng}']
    for wl in (3, 4):
        W = 1 << wl; NB = A // W; extra = A - NB * W
        G = D[:, :NB * W].reshape(len(D), NB, W); R = (G ^ G[:, :, :1] ^ G[:, :1, :] ^ G[:, :1, :1])[:, 1:, 1:]
        V = Span(); [V.add(iv(R[:, b, :])) for b in range(NB - 1)]
        Z = Span(); [Z.add(iv(R[:, b, x])) for b in range(NB - 1) for x in range(W - 1)]
        z, v, nx = Z.dim(), V.dim(), W - 1
        r = math.ceil(v * z * nx / ((z - 1) + 2 * (nx - 2) + 2 * v)) if z else 0
        bankL1 = NB + (1 if extra else 0) - 1 - (11 - wl); lowL1 = (W - 1 - wl) - ng
        out.append(f'W{W}: V {v} Z {z} r {r} + L1 {bankL1}+{lowL1} = {r + bankL1 + lowL1}'); tot.setdefault(W, []).append(r + bankL1 + lowL1)
    print(' | '.join(out), flush=True)
print(f'J {J} loaders {nL} mode {mode}: sum W8 {sum(tot[8])}  sum W16 {sum(tot[16])}  sum min(W8,W16) {sum(map(min, tot[8], tot[16]))}')
