# own code (12-10, kaggle-notes #23): generic separable AND-XOR (XAG) synthesizer for one ANGLE_k chemistry loader,
# on the verifier's lanes (loader_l2.load). Model (W = 16, i.e. the type-A split): bank h = addr >> 4 (77 values), low
# l = addr & 15. L1 = full bank decoder (77 - 1 - 7 = 69 ANDs) + low decoder (11 nonlinear 4-bit functions minus the
# gauge features b5^b6 the words already carry). L2 product = (alpha(h) + lam(l))(beta(h) + mu(l)) with output mask c: its
# bank x low interaction is c(x)(beta(x)lam + alpha(x)mu). With R(b) = the bank slices of the delta (35 x 15 after removing
# bank-only / low-only parts), the loader is valid iff V = span_b R(b) lies in S = span{c_i(x)lam_i, c_i(x)mu_i}.
# Search: greedy with exhaustive mask scan (xag_cscan.c). Each step takes the mask c with the largest number of new useful
# elements (c(x)lam in V+S, not in S); when none exists it plants a waste pair. The result is checked exactly on all lanes:
# alpha, beta are solved per bank, the products are evaluated, and every delta must lie in span(features, products).
# Counting bound of this model (loader_bounds in the 12-10 notes): r >= v z nx / ((z-1) + 2(nx-2) + 2v).
# usage: python3 -I xag_synth.py <angle_k.kmx> <base.npz> <k> <seed> [max_products] [plant: rand|unit]
import sys, os, time, ctypes, random, collections, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import load, Span

NX = 15
def iv(M): return int(''.join(map(str, np.asarray(M, np.uint8).reshape(-1).tolist())), 2)

def main():
    path, base, k, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    rmax = int(sys.argv[5]) if len(sys.argv) > 5 else 400
    plant = sys.argv[6] if len(sys.argv) > 6 else 'rand'
    rng = random.Random(seed)
    lib = ctypes.CDLL(os.environ.get('XAG_CSCAN', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xag_cscan.so')))
    X = load(path, base, k); A = X['A']
    def bits(v): return np.unpackbits(np.frombuffer(v.to_bytes((2 * A + 7) // 8, 'little'), np.uint8), bitorder='little')[:2 * A]
    D = np.array([bits(d)[:A] for d in X['delta']], np.uint8)          # 35 x A (deltas are pass-invariant)
    ad = np.arange(A); hb, lb = ad >> 4, ad & 15; NBK = hb.max() + 1
    # tensor over (bank, low) with don't-care cells of the partial last bank
    T = np.zeros((35, NBK, 16), np.uint8); defined = np.zeros((NBK, 16), bool)
    T[:, hb, lb] = D; defined[hb, lb] = True
    R = (T ^ T[:, :, :1] ^ T[:, :1, :] ^ T[:, :1, :1])[:, 1:, 1:]      # 35 x (NBK-1) x 15
    dfn = defined[1:, 1:]
    Zs = Span(); zb = []
    for b in range(NBK - 1):
        for x in range(NX):
            if dfn[b, x] and Zs.add(iv(R[:, b, x])): zb.append(R[:, b, x].copy())
    z = len(zb); Zm = np.array(zb, np.uint8)                          # z x 35
    # coordinates of every column in the Z basis
    Sz = Span(); [Sz.add(iv(Zm[j]), 1 << (z - 1 - j)) for j in range(z)]
    def zco(col):
        r, c = Sz.red(iv(col), 0, True); assert r == 0; return c       # bit (z-1-j) = coefficient of basis j
    m = z * NX
    def elem(c, lam):  # c: z-bit int (bit z-1-j <-> basis j), lam: 15-bit int (bit 14-x <-> low diff x)
        v = 0
        for j in range(z):
            if c >> (z - 1 - j) & 1: v |= lam << ((z - 1 - j) * NX)
        return v
    slices = []
    for b in range(NBK - 1):
        v = 0
        for x in range(NX):
            if dfn[b, x]:
                c = zco(R[:, b, x])
                for j in range(z):
                    if c >> (z - 1 - j) & 1: v |= 1 << ((z - 1 - j) * NX + (14 - x))
        slices.append(v)
    full = [b for b in range(NBK - 1) if dfn[b].all()]; part = [b for b in range(NBK - 1) if not dfn[b].all()]
    V = Span(); [V.add(slices[b]) for b in full]
    # partial bank: free (don't-care) coordinates -> add them as free directions of the target space
    freeE = [1 << ((z - 1 - j) * NX + (14 - x)) for b in part for x in range(NX) if not dfn[b, x] for j in range(z)]
    freeE = list(dict.fromkeys(freeE))
    print(f'k {k}: banks {NBK} (partial {part}), z {z}, m {m}, dim V {V.dim()} (+{len(part)} partial)', flush=True)
    v = V.dim() + len(part); bound = -(-v * z * NX // ((z - 1) + 2 * (NX - 2) + 2 * v))
    print(f'counting bound of the model: r >= {bound}', flush=True)
    # greedy
    S = Span(); prods = []; nw = 8; t0 = time.time()
    hist = (ctypes.c_longlong * 16)(); K = 4096; best = (ctypes.c_uint32 * K)(); nb = ctypes.c_int()
    def part_ok():
        W_ = S.copy(); [W_.add(e) for e in freeE]
        return all(W_.has(slices[b]) for b in part)
    def target_ok():
        return all(S.has(slices[b]) for b in full) and part_ok()
    def deficit():
        W_ = S.copy(); n0 = W_.dim()
        for b in full: W_.add(slices[b])
        return W_.dim() - n0
    def kern(Sp, c):  # {lam : c(x)lam in Sp}
        s = Span(); ker = []
        for x in range(NX):
            lam = 1 << (14 - x); r, t = s.red(Sp.fred(elem(c, lam)), lam, True)
            if r: s.piv[r.bit_length() - 1] = (r, t)
            else: ker.append(t)
        return ker
    while not target_ok() and len(prods) < rmax:
        VS = S.copy(); [VS.add(slices[b]) for b in full]
        if deficit() == 0:   # only the partial bank is left: fix it with unit low columns (its defined columns)
            W_ = S.copy(); [W_.add(e) for e in freeE]
            rv = W_.fred(slices[part[0]])
            cs = [sum(1 << (z - 1 - j) for j in range(z) if rv >> ((z - 1 - j) * NX + (14 - x)) & 1) for x in range(NX)]
            nz = [(x, c) for x, c in enumerate(cs) if c]
            x0, c0 = nz[0]
            if len(nz) > 1 and nz[1][1] == c0: prods.append((c0, 1 << (14 - x0), 1 << (14 - nz[1][0]))); nz = nz[2:]
            else: prods.append((c0, 1 << (14 - x0), 1 << (14 - (x0 + 1) % NX))); nz = nz[1:]
            for x, c in nz: prods.append((c, 1 << (14 - x), 1 << (14 - (x + 1) % NX)))
            for c, a, b2 in prods[-(len(prods) - len(prods) + 0) or None:]: pass
            for c, a, b2 in prods: S.add(elem(c, a)); S.add(elem(c, b2))
            print(f'  partial bank fixed with {len(prods)} products total', flush=True); break
        if m - VS.dim() > NX + z + 8 and plant == 'rand':
            g = 0
        else:
            img1 = np.zeros((z, NX, nw), np.uint64); img0 = np.zeros((z, NX, nw), np.uint64)
            S0 = S.copy()
            for j in range(z):
                for x in range(NX):
                    e = 1 << ((z - 1 - j) * NX + (14 - x))
                    for arr, sp in ((img1, VS), (img0, S0)):
                        r = sp.fred(e)
                        arr[z - 1 - j, x] = np.frombuffer(r.to_bytes(nw * 8, 'little'), np.uint64)
            g = lib.cscan(z, NX, nw, img1.ctypes.data_as(ctypes.c_void_p), img0.ctypes.data_as(ctypes.c_void_p), hist, best, K, ctypes.byref(nb))
        if g >= 1:
            cand = [best[i] for i in range(nb.value)]; c = rng.choice(cand)
            # the scanner's mask bit o is basis vector o of img (we stored basis j at row z-1-j) -> same int convention
            S0 = S.copy()
            L1 = kern(VS, c); L0s = Span(); [L0s.add(t) for t in kern(S0, c)]
            new = []
            for t in L1:
                if L0s.add(t): new.append(t)
            lam = new[0]; mu = new[1] if len(new) > 1 else None
            if mu is None:
                while True:
                    mu = rng.randrange(1, 1 << NX)
                    if mu != lam: break
            kind = f'gain {min(g, 2)}'
        else:
            if plant == 'unit':
                j = len(prods) % z; c = 1 << j
            else:
                c = rng.randrange(1, 1 << z)
            lam = rng.randrange(1, 1 << NX); mu = rng.randrange(1, 1 << NX)
            while mu == lam: mu = rng.randrange(1, 1 << NX)
            kind = 'plant'
        S.add(elem(c, lam)); S.add(elem(c, mu)); prods.append((c, lam, mu))
        if len(prods) % 10 == 0 or kind != 'plant':
            print(f'  r {len(prods):3d} {kind}: deficit {deficit()}, dim S {S.dim()}, dim V+S {VS.dim()}, {time.time() - t0:.0f}s', flush=True)
    ok = target_ok(); r = len(prods)
    nbank = NBK - 1 - 7; ng = gauge_count(X, A, bits); nlow = 11 - ng
    print(f'RESULT k {k} seed {seed}: products {r} (cover {"complete" if ok else "INCOMPLETE"}), L1 {nbank} bank + {nlow} low = {nbank + nlow}, '
          f'total {r + nbank + nlow} (bound {bound} + {nbank + nlow} = {bound + nbank + nlow}); frontier {len(X["l1"]) + len(X["l2"])}', flush=True)
    if ok: verify(X, A, D, hb, lb, NBK, z, Zm, prods, elem, slices, full, part, freeE, ng)

def gauge_count(X, A, bits):
    ad = np.arange(A); g = Span(); lin = Span()
    for i in range(4): lin.add(iv(((np.arange(16) >> i) & 1)))
    lin.add(iv(np.ones(16, np.uint8)))
    n = 0
    for j in range(5):
        b = bits(X['basis0'][1 + len(X['sel']) + 7 * j + 5] ^ X['basis0'][1 + len(X['sel']) + 7 * j + 6])
        if (b[:A] == b[A:]).all() and all(len(set(b[:A][(ad & 15) == x])) == 1 for x in range(16)):
            n += lin.add(iv(b[:A][:16]))
    return n

def verify(X, A, D, hb, lb, NBK, z, Zm, prods, elem, slices, full, part, freeE, ng):
    """exact lane check: solve alpha, beta per bank, evaluate the products on all addresses, and test that every delta is in
    span(bank functions, low functions, products)."""
    E = Span(); els = []
    for i, (c, lam, mu) in enumerate(prods):
        for t, q in enumerate((lam, mu)):
            e = elem(c, q)
            if E.add(e, 1 << len(els)): pass
            els.append((i, t))
    alpha = np.zeros((len(prods), NBK), np.uint8); beta = np.zeros((len(prods), NBK), np.uint8)
    Ep = E.copy(); [Ep.add(f, 0) for f in freeE]
    for b in full + part:
        r, co = (E if b in full else Ep).red(slices[b], 0, True); assert r == 0
        for n, (i, t) in enumerate(els):
            if co >> n & 1:
                (beta if t == 0 else alpha)[i, b + 1] ^= 1
    def low(q): return np.array([0] + [(q >> (14 - x)) & 1 for x in range(NX)], np.uint8)
    F = Span()
    def vec(a): return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little').tobytes(), 'little')
    for b in range(NBK): F.add(vec(hb == b))
    for x in range(16): F.add(vec(lb == x))
    n0 = F.dim()
    for i, (c, lam, mu) in enumerate(prods):
        u = alpha[i, hb] ^ low(lam)[lb]; w = beta[i, hb] ^ low(mu)[lb]
        F.add(vec(u & w))
    bad = sum(not F.has(vec(D[o])) for o in range(35))
    print(f'VERIFY lanes: feature dim {n0} (bank {NBK} + low 16 - 1), +{F.dim() - n0} products; deltas outside the span: {bad}/35 '
          f'-> {"OK" if bad == 0 else "FAIL"}', flush=True)

if __name__ == '__main__':
    main()
