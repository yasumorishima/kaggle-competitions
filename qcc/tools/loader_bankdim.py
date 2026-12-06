# own code (12-06, kaggle-notes #23): the bank x low tensor view of one ANGLE_k loader.
# Model credit: goodpjw2008, "QCC | Shorter Chemistry Loaders" (Kaggle, Apache-2.0, method text read as data): an address is
# bank = addr >> 4 (77 banks) and low = addr & 15; a product (alpha(bank)+q1(low))(beta(bank)+q2(low)) adds
# c (x) (alpha q2 + beta q1) to the bank-varying part, i.e. 2 rank-one elements c(x)q sharing the output mask c, so the
# product count is about D/2, D = dim of the span of the bank slices M_b (35 x 16 output-by-low matrices) modulo what is
# free: bank-only terms (e_o (x) 1), terms common to all banks (low-only), and slices of mixed features of the loader.
# This file measures D for the delta of each loader and the rank-one structure of the products actually used.
# usage: python3 -I loader_bankdim.py <angle_k.kmx> <base.npz> <k>
import sys, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import load, Span

def bits(v, A):
    return np.unpackbits(np.frombuffer(v.to_bytes((2 * A + 7) // 8, 'little'), np.uint8), bitorder='little')[:A]

def main():
    path, base, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
    X = load(path, base, k); A = X['A']; NB = 76      # full banks 0..75 (bank 76 holds addresses 1216..1218 only)
    D = np.array([bits(d, A) for d in X['delta']])   # 35 x A (forward lanes; deltas are pass-invariant)
    M = D[:, :NB * 16].reshape(35, NB, 16)            # o, bank, low
    def slice_vec(T):  # T: 35 x 16 -> int, after removing the constant-over-low part per output (bank-only term)
        T = T ^ T[:, :1]                              # subtract column 0 => kill e_o (x) 1
        return int(''.join(map(str, T[:, 1:].reshape(-1).tolist())), 2) if T.any() else 0
    # differences to bank 0 kill the common (low-only) part
    vs = [slice_vec(M[:, b] ^ M[:, 0]) for b in range(1, NB)]
    s = Span(); Dbasic = sum(s.add(v) for v in vs)
    # mixed features: features of the loader (pass-invariant ones) that are neither bank-only nor low-only
    F = X['basis0'] + [a[2] for a in X['l1']]
    mixed = []
    for f in F:
        fb = bits(f, A)
        if not np.array_equal(fb, bits(f >> A, A)): continue   # pass-dependent feature
        G = fb[:NB * 16].reshape(NB, 16)
        bank_only = (G == G[:, :1]).all(); low_only = (G == G[:1, :]).all()
        if not (bank_only or low_only): mixed.append(G)
    # a mixed feature h(b,x) can be added to any output: its slices e_o (x) h(b,.) are free
    s2 = s.copy(); before = s2.dim()
    for G in mixed:
        for o in range(35):
            for b in range(1, NB):
                T = np.zeros((35, 16), np.uint8); T[o] = G[b] ^ G[0]
                s2.add(slice_vec(T))
    print(f'k {k}: L1 {len(X["l1"])} L2 {len(X["l2"])} | D (bank slices, mod bank-only and common) = {Dbasic}  '
          f'-> D/2 = {Dbasic / 2:.1f}; mixed pass-invariant features {len(mixed)}; '
          f'span incl. mixed-feature slices {s2.dim()} (grows by {s2.dim() - before}: mixed features add, not remove)')
    # how much of the target span do the mixed features remove? project: D_eff = dim(V + Mix) - dim(Mix)
    sm = Span()
    for G in mixed:
        for o in range(35):
            for b in range(1, NB):
                T = np.zeros((35, 16), np.uint8); T[o] = G[b] ^ G[0]; sm.add(slice_vec(T))
    dm = sm.dim(); [sm.add(v) for v in vs]
    print(f'   D_eff = dim(V + mixed) - dim(mixed) = {sm.dim() - dm}  (mixed span {dm})')
    # rank of the per-output-group structure: output space actually used
    s3 = Span(); print('   rank of deltas', sum(s3.add(d) for d in X['delta']))

if __name__ == '__main__': main()
