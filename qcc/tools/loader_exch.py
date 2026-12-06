# own code (12-06, kaggle-notes #23): exchange search on the L2 layer of one ANGLE_k chemistry loader.
# Motivation / credit: maoxin123, "QCC 33.625 | 3,224-CCX Chemistry Loader" (Kaggle, Apache-2.0), showed that loader 11
# can go 239 -> 238 CCX with the same words ("P = 95 -> 94"). That notebook only embeds the circuit (no method code);
# this file is our own method, read from the circuit structure (tools/loader_l2.py), not a copy.
# Model (lane vectors over both passes, as in loader_xag.py): F = span(const, address, word bits, L1 ANDs);
# P = the r L2 products p_i; every output delta d_o = sum_i C[i,o] p_i  (mod F). A product q = (u.F)(v.F) that lies in
# span(F, P) has P-coordinates y(q). Replace a set D of products by a set N of new products: valid iff
#   proj_D(span N) contains colspace(C_D)   (outputs only need their own D-part)   -> gain |D| - |N|, |N| >= rank(C_D).
# So a gain needs D with rank(C_D) < |D| and new products whose D-projections lie in, and span, colspace(C_D).
# usage: python3 -I loader_exch.py <angle_k.kmx> <base.npz> <k> [n_random_u]
import sys, random, itertools, time
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import load, Span

def main():
    path, base, k = sys.argv[1], sys.argv[2], int(sys.argv[3]); nrand = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
    X = load(path, base, k); t0 = time.time()
    Fv = []; SF = Span()
    for v in X['basis0'] + [a[2] for a in X['l1']]:
        if SF.add(v): Fv.append(v)
    nF = len(Fv); P = [a[2] for a in X['l2']]; r = len(P)
    # span(F, P) with tags: bit i of the tag (i < r) = coordinate on p_i
    S = SF.copy()
    S.piv = {h: (v, 0) for h, (v, c) in SF.piv.items()}
    for i, p in enumerate(P): assert S.add(p, 1 << i), 'L2 products dependent mod F'
    C = []
    for d in X['delta']:
        rr, c = S.red(d, 0, True); assert rr == 0; C.append(c)      # C[o] = r-bit P-coordinate vector of output o
    # output space U = span of C[o] (as r-bit vectors)
    def rank(vs):
        s = Span(); return sum(s.add(v) for v in vs)
    U = [c for c in C]; dimU = rank(U)
    # factor pool: factors of every AND, their sums, single features, random sparse sums of features
    def coordF(v):
        rr, c = SF.red(v, 0, True); return rr == 0
    pool = []
    for a, b, g, _ in X['ands']: pool += [a, b, a ^ b]
    pool += Fv
    rng = random.Random(k)
    for _ in range(nrand):
        m = 0
        for j in rng.sample(range(nF), rng.choice([2, 2, 3, 4])): m ^= Fv[j]
        pool.append(m)
    pool = list(dict.fromkeys(v for v in pool if v and v != X['FULL']))
    # library: for each u, the subspace Y_u of P-coordinates of products u * (v.F) that lie in span(F, P)
    Ys = []   # list of bases (lists of r-bit ints), nontrivial only
    nontriv = 0
    for m in pool:
        s = Span(); ys = []
        for j, f in enumerate(Fv):
            rr, c = S.fred(m & f, 0, True)
            # eliminate the residual among this u's products, carrying the P-coordinate tag
            rr2, c2 = s.red(rr, c, True)
            if rr2: s.piv[rr2.bit_length() - 1] = (rr2, c2)
            elif c2: ys.append(c2)
        if ys:
            B = Span(); basis = [y for y in ys if B.add(y)]
            if any(bin(y).count('1') > 1 for y in basis) or len(basis) > 1:
                Ys.append(basis); nontriv += 1
    print(f'k {k}: r {r}, dim F {nF}, dim U {dimU}, pool {len(pool)}, u with a nontrivial library {nontriv} ({time.time()-t0:.0f} s)')
    # all library vectors (span of each Y_u); keep a capped enumeration of each subspace
    lib = set()
    for basis in Ys:
        if len(basis) <= 12:
            for mask in range(1, 1 << len(basis)):
                y = 0
                for t in range(len(basis)):
                    if mask >> t & 1: y ^= basis[t]
                lib.add(y)
        else:
            lib.update(basis)
            for _ in range(4096):
                y = 0
                for b in basis:
                    if rng.random() < .5: y ^= b
                if y: lib.add(y)
    units = {1 << i for i in range(r)}; lib -= units; lib.discard(0)
    print(f'  library vectors (non-unit) {len(lib)}; weight histogram', sorted(collections_counter(bin(y).count("1") for y in lib).items())[:12])
    # greedy exchange: start from all units, try to add library vectors and drop units while U stays covered
    def covers(B):
        s = Span(); [s.add(b) for b in B]; return all(s.has(u) for u in U)
    best = r; libl = list(lib)
    # directed: for each library y, the units it can replace: drop units in supp(y) greedily
    gains = []
    for y in libl:
        B = [1 << i for i in range(r)] + [y]
        supp = [i for i in range(r) if y >> i & 1]
        dropped = []
        for i in supp:
            B2 = [b for b in B if b != 1 << i]
            if covers(B2): B = B2; dropped.append(i)
        if len(dropped) >= 1: gains.append((len(dropped) - 1, y, dropped))
    gains.sort(key=lambda t: -t[0])
    print('  single-vector swaps: best net gain', gains[0][0] if gains else None, ' swaps with 1 drop:', sum(1 for g in gains if g[0] == 0))
    # pair / group search: combine swaps that each drop one unit; a gain appears when n added vectors drop n+1 units
    swap1 = [(y, d[0]) for g, y, d in gains if g == 0]
    found = None; t1 = time.time()
    # greedy randomized accumulation
    for trial in range(200):
        rng.shuffle(swap1); B = [1 << i for i in range(r)]; added = 0
        for y, i in swap1:
            B.append(y); added += 1
            supp = [j for j in range(r) if y >> j & 1 and (1 << j) in B]
            rng.shuffle(supp); drop = 0
            for j in supp:
                B2 = [b for b in B if b != 1 << j]
                if covers(B2): B = B2; drop += 1
            if drop == 0: B.pop(); added -= 1
        if len(B) < r: found = B; break
        if time.time() - t1 > 120: break
    print(f'  randomized accumulation: best size {len(found) if found else r} ({time.time()-t0:.0f} s)')
    return found

def collections_counter(it):
    import collections; return collections.Counter(it)

if __name__ == '__main__': main()
