# own code (12-09, kaggle-notes #23): factor-type audit of one ANGLE_k chemistry loader -- the first piece of the
# "factor-type re-synthesizer". Answers, on the verifier's lanes (loader_l2.load), whether a cheaper factor type exists:
#  sep  : for a contiguous bank x low split (low = W addresses), the share of L2 products whose two factors are
#         alpha(bank) + q(low) (the type-B model of loader_tdec.py) and whether their elements cover V.
#  split: for every 3-bit low subset of the 11 address bits (full banks only), dim V, the output span Z and
#         Q = Z*7 - dim V (the room the waste lives in; the frontier type-B loaders use waste 37..45 of Q).
#  dsum : for W = 16, dim(V.f) for every functional f on the 15 low differences; a direct-sum cover costs
#         sum over 8 blocks of dim(V.f) products (lower = cheaper separable cover).
# usage: python3 -I loader_ftype.py <angle_k.kmx> <base.npz> <k> [sep|split|dsum ...]
import sys, itertools, collections, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import load, Span

def iv(a): return int(''.join(map(str, np.asarray(a, np.uint8).reshape(-1).tolist())), 2) if np.size(a) else 0

def lanes(X, v):
    A = X['A']
    return np.unpackbits(np.frombuffer(v.to_bytes((2 * A + 7) // 8, 'little'), np.uint8), bitorder='little')[:A]

def tensor(X, low_bits):
    A = X['A']; D = np.array([lanes(X, d) for d in X['delta']]); n = len(low_bits)
    rest = [i for i in range(11) if i not in low_bits]; ad = np.arange(A)
    li = sum(((ad >> t) & 1) << j for j, t in enumerate(low_bits)); bi = sum(((ad >> t) & 1) << j for j, t in enumerate(rest))
    full = [b for b in sorted(set(bi.tolist())) if (bi == b).sum() == 1 << n]
    T = np.zeros((35, len(full), 1 << n), np.uint8)
    for j, b in enumerate(full):
        m = np.nonzero(bi == b)[0]; T[:, j, li[m]] = D[:, m]
    return (T ^ T[:, :, :1] ^ T[:, :1, :] ^ T[:, :1, :1])[:, 1:, 1:]

def spans(R):
    V = Span(); [V.add(iv(R[:, b, :])) for b in range(R.shape[1])]
    Z = Span(); [Z.add(iv(R[:, b, l])) for b in range(R.shape[1]) for l in range(R.shape[2])]
    return V, Z

def sep(X, W):
    n = W - 1; A = X['A']; R = tensor(X, list(range(n.bit_length())))
    F = Span(); [F.add(v) for v in X['basis0'] + [a[2] for a in X['l1']]]
    S = F.copy(); S.piv = {h: (v, 0) for h, (v, c) in F.piv.items()}
    P = [a[2] for a in X['l2']]; [S.add(p, 1 << i) for i, p in enumerate(P)]
    cm = [0] * len(P)
    for o, d in enumerate(X['delta']):
        r, c = S.red(d, 0, True)
        for i in range(len(P)):
            if c >> i & 1: cm[i] |= 1 << o
    NB = A // W; ok = 0; E = Span()
    for i, a in enumerate(X['l2']):
        g = [lanes(X, a[t])[:NB * W].reshape(NB, W) for t in (0, 1)]; d = [x ^ x[:, :1] for x in g]
        if all((x == x[0]).all() for x in d):
            ok += 1
            for x in d:
                q = x[0][1:]; M = np.zeros((35, n), np.uint8)
                for o in range(35):
                    if cm[i] >> o & 1: M[o] = q
                E.add(iv(M))
    V, Z = spans(R); H = E.copy(); [H.add(v) for h, (v, c) in V.piv.items()]
    print(f'sep W={W}: separable products {ok}/{len(P)}, dim V {V.dim()}, Z {Z.dim()}, '
          f'{"covers V" if ok == len(P) and H.dim() == E.dim() else "does not cover V"}')

def split(X):
    res = []
    for T in itertools.combinations(range(11), 3):
        R = tensor(X, list(T))
        if R.shape[1] < 139: continue
        V, Z = spans(R); res.append((Z.dim() * 7 - V.dim(), T, R.shape[1] + 1, V.dim(), Z.dim()))
    res.sort()
    print('split: best 5 low triples (Q, low bits, full banks, dim V, Z):', res[:5])
    print('       contiguous (0,1,2):', [r for r in res if r[1] == (0, 1, 2)])

def dsum(X):
    R = tensor(X, [0, 1, 2, 3]); n = 15
    rows = [[iv(R[o, :, j]) for j in range(n)] for o in range(35)]
    dims = collections.Counter()
    for f in range(1, 1 << n):
        piv = {}
        for o in range(35):
            v = 0
            for j in range(n):
                if f >> j & 1: v ^= rows[o][j]
            while v:
                h = v.bit_length() - 1
                if h in piv: v ^= piv[h]
                else: piv[h] = v; break
        dims[len(piv)] += 1
    lo = min(dims); print(f'dsum W=16: dim(V.f) histogram {sorted(dims.items())}; direct-sum cover >= 8*{lo} = {8 * lo} products')

if __name__ == '__main__':
    X = load(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    print(f'k {sys.argv[3]}: L1 {len(X["l1"])}, L2 {len(X["l2"])}')
    for m in (sys.argv[4:] or ['sep', 'split', 'dsum']):
        if m == 'sep': [sep(X, W) for W in (8, 16)]
        elif m == 'split': split(X)
        elif m == 'dsum': dsum(X)
