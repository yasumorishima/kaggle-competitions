# own code (12-09, kaggle-notes #42): line-cover model of a type-B ANGLE_k loader (bank = addr>>3, low = addr&7) and the
# searches used to test the "change the words of cheap rows, keep fewer products" idea (maoxin123 v4's k7 240 -> 239).
#   Model: every L2 product is separable, (alpha(b)+lam(x))(beta(b)+mu(x)), so the residual of the 35 deltas (bank-only and
#   low-only parts removed) is sum_i c_i (x) (alpha_i (x) mu_i + beta_i (x) lam_i). With a full bank decoder (L1 = 153 bank
#   classes - 9 linear features = 144) the bank vectors are free, so a set of P products realises the loader iff
#   V_L = span{bank slices R_b, b locked} (inside Z (x) F2^7, 30 x 7 = 210 dims) lies in T = span{c_i (x) S_i}, S_i = <mu_i, lam_i>.
#   Freeing a bank (its delta may change) removes its slice from V_L; a free bank needs only one cheap row (one-body row with
#   small |eigenvalue of h1'|) because the slice can be any element of T.
# usage: python3 -I loader_lines.py <angle_k.kmx> <base.npz from loader_words.py> <k> <free banks, e.g. "range(0,9)">
#            dims                      -> dim V, dim V_L, dim T, nullspace sizes
#            ls <seed> <iters>         -> drop one product, then single-line replacement local search (defect -> 0 means P-1)
#   (the kappa-extension, Phi-greedy and dependency-support tests of 12-09 were run from scratchpad copies; results in #42)
import sys, random, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import load, Span

def bits(v, n): return np.unpackbits(np.frombuffer(v.to_bytes((n + 7) // 8, 'little'), np.uint8), bitorder='little')[:n]
def rref(A):
    A = (A % 2).astype(np.uint8); m, n = A.shape; piv = []; r = 0
    for c in range(n):
        if r >= m: break
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0: continue
        p = r + nz[0]
        if p != r: A[[r, p]] = A[[p, r]]
        rows = np.nonzero(A[:, c])[0]; A[rows[rows != r]] ^= A[r]; piv.append(c); r += 1
    return A[:r], piv
def null(A):
    m, n = A.shape
    if m == 0: return np.eye(n, dtype=np.uint8)
    R, piv = rref(A); fr = [c for c in range(n) if c not in set(piv)]; N = np.zeros((len(fr), n), np.uint8)
    for t, f in enumerate(fr):
        N[t, f] = 1
        for i, p in enumerate(piv): N[t, p] = R[i, f]
    return N
def i2b(v, n): return np.array([(v >> i) & 1 for i in range(n)], np.uint8)
def b2i(b): return int(sum(int(x) << i for i, x in enumerate(b)))
NO, NX = 35, 7; DIM = NO * NX
def vec(c, s):
    v = 0
    for o in range(NO):
        if c >> o & 1: v |= s << (NX * o)
    return v

class TypeB:
    def __init__(self, kmx, base, k, free):
        X = load(kmx, base, k); A = X['A']; NB = A // 8; self.NB = NB; ref = NB - 1
        G = lambda v: bits(v, 2 * A)[:NB * 8].reshape(NB, 8)
        D = np.array([G(d) for d in X['delta']]); R = D ^ D[:, :, :1] ^ D[:, ref:ref + 1, :] ^ D[:, ref:ref + 1, :1]
        self.lock = [b for b in range(NB) if b not in free]
        self.slices = {b: sum(int(R[o, b, x]) << (NX * o + x - 1) for o in range(NO) for x in range(1, 8)) for b in range(NB)}
        prods = []
        for (x, y, g, _) in X['l2']:
            fx, fy = G(x), G(y)
            for f in (fx, fy): assert not (f ^ f[:, :1] ^ f[:1, :] ^ f[0, 0]).any(), 'non-separable factor'
            s7 = lambda f: sum(int(f[ref, xx] ^ f[ref, 0]) << (xx - 1) for xx in range(1, 8))
            prods.append((fx[:, 0] ^ fx[ref, 0], s7(fx), fy[:, 0] ^ fy[ref, 0], s7(fy)))
        # output masks c_i from R_o = sum_i c_i[o] N_i (all banks)
        S = Span()
        flatN = lambda al, la, be, mu: sum(int(al[b]) << (NX * b + xx - 1) for b in range(NB) for xx in range(1, 8) if mu >> (xx - 1) & 1) ^ \
                                       sum(int(be[b]) << (NX * b + xx - 1) for b in range(NB) for xx in range(1, 8) if la >> (xx - 1) & 1)
        for i, (al, la, be, mu) in enumerate(prods): S.add(flatN(al, la, be, mu), 1 << i)
        C = [0] * len(prods)
        for o in range(NO):
            v, c = S.red(sum(int(R[o, b, xx]) << (NX * b + xx - 1) for b in range(NB) for xx in range(1, 8)), 0, True)
            assert v == 0, 'output not in product span'
            for i in range(len(prods)):
                if c >> i & 1: C[i] |= 1 << o
        self.lines = [(C[i], mu, la) for i, (al, la, be, mu) in enumerate(prods)]
        V = Span(); self.VL = [self.slices[b] for b in self.lock if V.add(self.slices[b])]
def span_of(ls):
    S = Span()
    for (c, a, b) in ls: S.add(vec(c, a)); S.add(vec(c, b))
    return S
def defect(ls, VL):
    S = span_of(ls); U = Span(); return sum(U.add(S.fred(v)) for v in VL)
def mat(vs): return np.array([i2b(v, DIM) for v in vs], np.uint8).reshape(len(vs), DIM)
SUBS = [(a, b) for a in range(1, 128) for b in range(a + 1, 128) if (a ^ b) > b]
def best_lines(ls_other, VL):
    """all lines c (x) S that cover 2 dims of the image of V_L modulo span(ls_other)"""
    S = span_of(ls_other); U = Span(); imgs = [r for r in (S.fred(v) for v in VL) if U.add(r)]
    if not imgs: return 0, []
    T2 = S.copy(); [T2.add(u) for u in imgs]
    K = null(mat([v for (h, (v, c)) in T2.piv.items()])).reshape(-1, NO, NX)
    Ms = {s: ((K @ i2b(s, NX)) % 2).astype(np.uint8) for s in range(1, 128)}; Bs = {s: null(Ms[s]) for s in Ms}
    out = []
    for (a, b) in SUBS:
        if len(Bs[a]) == 0: continue
        Y = null((Ms[b] @ Bs[a].T) % 2)
        if len(Y) == 0: continue
        Cs = (Y @ Bs[a]) % 2
        for y in range(1, 1 << min(len(Cs), 12)):
            c = b2i(np.bitwise_xor.reduce(Cs[[t for t in range(len(Cs)) if y >> t & 1]], 0))
            g = Span()
            if g.add(S.fred(vec(c, a))) + g.add(S.fred(vec(c, b))) == 2: out.append((c, a, b))
    return len(imgs), out

if __name__ == '__main__':
    kmx, base, k, frees, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
    M = TypeB(kmx, base, k, set(eval(frees))); P = len(M.lines)
    allV = Span(); dV = sum(allV.add(M.slices[b]) for b in range(M.NB))
    print(f'k{k}: products {P}, dim V (all banks) {dV}, dim V_L {len(M.VL)}, dim T {span_of(M.lines).dim()}, '
          f'nullspace 210-dim V_L {210 - len(M.VL)}')
    if mode == 'ls':
        rng = random.Random(int(sys.argv[6])); ls = M.lines[:]; ls.pop(rng.randrange(P)); d = defect(ls, M.VL)
        for it in range(int(sys.argv[7])):
            i = rng.randrange(len(ls)); other = ls[:i] + ls[i + 1:]
            dU, cand = best_lines(other, M.VL)
            if dU == 0: ls, d = other, 0
            elif cand and dU - 2 <= d: ls, d = other + [rng.choice(cand)], dU - 2
            if it % 20 == 0 or d == 0: print('it', it, 'defect', d, 'lines', len(ls), flush=True)
            if d == 0: print('FOUND', len(ls), ls); break
