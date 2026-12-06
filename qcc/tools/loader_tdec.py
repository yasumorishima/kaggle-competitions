# own code (12-06, kaggle-notes #23): paired tensor decomposition for the type-B ("group start") ANGLE_k loaders
# (k = 0, 1, 5, 7, 11: 144 bank functions + r products). Our reimplementation; no public code was run or copied.
# Credits for the ideas: goodpjw2008, "QCC | Shorter Chemistry Loaders" (Apache-2.0; method text read as data: bank x low
# split, a product (alpha+q1)(beta+q2) covers c(x)q1 and c(x)q2, planted elements, beam search); maoxin123, "QCC 33.625 |
# 3,224-CCX Chemistry Loader" (Apache-2.0; loader 11 at 94 products via a "planted super-vector subspace").
# Model (verified exactly on the frontier loaders 1, 5, 7, 11): bank = addr >> 3, low x = addr & 7. After removing the
# bank-only and low-only parts, the delta is a tensor R (35 outputs x 151 bank differences x 7 low differences); V = span of
# its 151 bank slices (35 x 7 matrices). A product with output mask c and low parts q1, q2 gives the two rank-one
# elements c(x)q1, c(x)q2; the loader is valid iff V is inside span(E). So 2r = 151 + waste, waste = dim(span E) - 151.
# The frontier circuits: ~18 "planted" products of pure waste first, then ~75 zero-waste pairs (both elements inside
# H = V + span(planted)). Old 11: waste 39 (95), new 11: waste 37 (94), k1/k5/k7: waste 41 (96).
# usage: python3 -I loader_tdec.py <angle_k.kmx> <base.npz> <k> validate <m>       (keep the first m products, re-complete)
#        python3 -I loader_tdec.py <angle_k.kmx> <base.npz> <k> search <seconds> <seed> <out.json>
import sys, json, time, random, itertools, collections, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import load, Span

NO, NX = 35, 7

def tensor(X):
    A = X['A']; W = 8; NB = A // W
    def G(v):
        b = np.unpackbits(np.frombuffer(v.to_bytes((2 * A + 7) // 8, 'little'), np.uint8), bitorder='little')[:A]
        return b[:NB * W].reshape(NB, W)
    D = np.array([G(d) for d in X['delta']])
    R = (D ^ D[:, :, :1] ^ D[:, :1, :] ^ D[:, :1, :1])[:, 1:, 1:]
    return R, G

def iv(M): return int(''.join(map(str, np.asarray(M, np.uint8).reshape(-1).tolist())), 2)
def elem(z, q):  # z: 35-bit int (bit o = output o), q: 7-bit int (bit j (MSB first) = low column j+1)
    M = np.zeros((NO, NX), np.uint8)
    for o in range(NO):
        if z >> o & 1: M[o] = [(q >> (6 - j)) & 1 for j in range(NX)]
    return iv(M)

ELEM = {}
def el(z, q):
    key = (z, q)
    if key not in ELEM: ELEM[key] = elem(z, q)
    return ELEM[key]

def products_of(X, G):
    F = Span(); [F.add(v) for v in X['basis0'] + [a[2] for a in X['l1']]]
    S = F.copy(); S.piv = {h: (v, 0) for h, (v, c) in F.piv.items()}
    P = [a[2] for a in X['l2']]
    for i, p in enumerate(P): S.add(p, 1 << i)
    cm = [0] * len(P)
    for o, d in enumerate(X['delta']):
        r, c = S.red(d, 0, True)
        for i in range(len(P)):
            if c >> i & 1: cm[i] |= 1 << o
    out = []
    for i, a in enumerate(X['l2']):
        g1, g2 = G(a[0]), G(a[1])
        q1 = iv((g1[0] ^ g1[0, 0])[1:]); q2 = iv((g2[0] ^ g2[0, 0])[1:])
        out.append((cm[i], q1, q2))
    return out

PLANES = None
def planes():
    global PLANES
    if PLANES is None:
        seen = set(); PLANES = []
        for a, b in itertools.combinations(range(1, 128), 2):
            key = frozenset({a, b, a ^ b})
            if key not in seen: seen.add(key); PLANES.append((a, b))
    return PLANES

def zero_waste_pairs(H):
    """all (z, (q1, q2)) with z(x)q1 and z(x)q2 in H; returned per plane as a kernel basis (list of z ints)."""
    # images of e_o (x) e_j mod H (canonical) -> linear in q
    base = [[H.fred(el(1 << o, 1 << (6 - j))) for j in range(NX)] for o in range(NO)]
    def img(o, q):
        v = 0
        for j in range(NX):
            if q >> (6 - j) & 1: v ^= base[o][j]
        return v
    out = []
    imgs = {q: [img(o, q) for o in range(NO)] for q in range(1, 128)}
    for a, b in planes():
        s = Span(); ker = []
        for o in range(NO):
            v = imgs[a][o] | (imgs[b][o] << 256)
            r, t = s.red(v, 1 << o, True)
            if r: s.piv[r.bit_length() - 1] = (r, t)
            else: ker.append(t)
        if ker: out.append(((a, b), ker))
    return out

def complete(H, start_elems, cands, rng, need):
    """randomized greedy: add zero-waste pairs (both elements new) until span = H. returns list of (z,a,b) or None."""
    S = Span(); [S.add(e) for e in start_elems]
    pool = []
    for (a, b), ker in cands:
        # all nonzero z in the kernel (cap the enumeration)
        d = len(ker)
        if d <= 10:
            for mask in range(1, 1 << d):
                z = 0
                for t in range(d):
                    if mask >> t & 1: z ^= ker[t]
                pool.append((z, a, b))
        else:
            for _ in range(2048):
                z = 0
                for t in range(d):
                    if rng.random() < .5: z ^= ker[t]
                if z: pool.append((z, a, b))
    chosen = []
    while S.dim() < need:
        rng.shuffle(pool); best = None
        for z, a, b in pool:
            e1, e2 = el(z, a), el(z, b)
            s2 = S.copy(); g = s2.add(e1) + s2.add(e2)
            if g == 2: best = (z, a, b, s2); break
        if best is None: return chosen, S.dim()
        z, a, b, S = best; chosen.append((z, a, b))
    return chosen, S.dim()

def expand(cands, rng):
    pool = []
    for (a, b), ker in cands:
        d = len(ker)
        if d <= 10:
            for mask in range(1, 1 << d):
                z = 0
                for t in range(d):
                    if mask >> t & 1: z ^= ker[t]
                pool.append((z, a, b))
        else:
            for _ in range(2048):
                z = 0
                for t in range(d):
                    if rng.random() < .5: z ^= ker[t]
                if z: pool.append((z, a, b))
    return list(dict.fromkeys(pool))

def span_of(elems):
    S = Span(); [S.add(e) for e in elems]; return S

def gain2(S, pool):
    out = []
    for p in pool:
        z, a, b = p; s2 = S.copy()
        if s2.add(el(z, a)) and s2.add(el(z, b)): out.append(p)
    return out

def local_search(H, start_elems, pool, rng, need, iters=3000, log=False):
    """matroid-parity heuristic: greedy adds of 2-gain pairs plus plateau swaps."""
    chosen = []; S = span_of(start_elems); best = (S.dim(), list(chosen))
    for it in range(iters):
        g = gain2(S, pool)
        if g:
            p = rng.choice(g); chosen.append(p); S.add(el(p[0], p[1])); S.add(el(p[0], p[2]))
            if S.dim() > best[0]: best = (S.dim(), list(chosen))
            if S.dim() >= need: return chosen, S.dim()
            continue
        if not chosen: break
        # plateau swap: drop one chosen pair, take another 2-gain pair in its place
        i = rng.randrange(len(chosen)); drop = chosen.pop(i)
        S = span_of(start_elems + [e for z, a, b in chosen for e in (el(z, a), el(z, b))])
        g = [p for p in gain2(S, pool) if p != drop]
        p = rng.choice(g) if g else drop
        chosen.append(p); S.add(el(p[0], p[1])); S.add(el(p[0], p[2]))
        if log and it % 200 == 0: print('   it', it, 'dim', S.dim(), flush=True)
    return best[1], best[0]

def setup(path, base, k):
    X = load(path, base, k); R, G = tensor(X)
    V = Span(); [V.add(iv(R[:, b, :])) for b in range(R.shape[1])]
    return X, R, G, V

def validate(path, base, k, m, seed=1):
    X, R, G, V = setup(path, base, k); prods = products_of(X, G)
    planted = [e for z, a, b in prods[:m] for e in (el(z, a), el(z, b))]
    H = V.copy(); [H.add(e) for e in planted]
    t0 = time.time(); cands = zero_waste_pairs(H)
    print(f'k {k}: dim V {V.dim()}, planted {m} products, dim H {H.dim()}, planes with zero-waste pairs {len(cands)} ({time.time()-t0:.1f} s)')
    rng = random.Random(seed); pool = expand(cands, rng); print('  pool of zero-waste pairs', len(pool))
    t0 = time.time(); ch, d = local_search(H, planted, pool, rng, H.dim(), iters=int(sys.argv[6]) if len(sys.argv) > 6 else 3000, log=True)
    print(f'  local search: {len(ch)} pairs, span {d}/{H.dim()} -> total products {m + len(ch)} {"COMPLETE" if d == H.dim() else ""} ({time.time()-t0:.0f} s)')

def state_eval(V, planted, rng):
    H = V.copy(); [H.add(e) for e in planted]
    c = zero_waste_pairs(H); pool = expand(c, rng)
    S = span_of(planted + [e for z, a, b in pool for e in (el(z, a), el(z, b))])
    return H, pool, H.dim() - S.dim()

def kernels_single(H):
    base = [[H.fred(el(1 << o, 1 << (6 - j))) for j in range(NX)] for o in range(NO)]
    out = {}
    for q in range(1, 128):
        s = Span(); ker = []
        for o in range(NO):
            v = 0
            for j in range(NX):
                if q >> (6 - j) & 1: v ^= base[o][j]
            r, t = s.red(v, 1 << o, True)
            if r: s.piv[r.bit_length() - 1] = (r, t)
            else: ker.append(t)
        out[q] = ker
    return out

def rand_in(ker, rng):
    while True:
        z = 0
        for t in ker:
            if rng.random() < .5: z ^= t
        if z: return z

def search(path, base, k, m0, target_waste, seconds, seed, outp, beam=4, ncand=300):
    """extend the first m0 frontier products with new planted products up to waste target_waste, scored by deficit."""
    X, R, G, V = setup(path, base, k); prods = products_of(X, G); rng = random.Random(seed)
    start = [p for p in prods[:m0]]
    def elems(ps): return [e for z, a, b in ps for e in (el(z, a), el(z, b))]
    H0, pool0, d0 = state_eval(V, elems(start), rng)
    print(f'k {k}: start m0={m0} waste {H0.dim()-V.dim()} deficit {d0} pool {len(pool0)}; target waste {target_waste} -> r = {(V.dim()+target_waste)//2}', flush=True)
    t0 = time.time(); beams = [(d0, start)]; tried = 0; best_overall = None
    while time.time() - t0 < seconds:
        newb = []
        for d, ps in beams:
            H = V.copy(); [H.add(e) for e in elems(ps)]; w = H.dim() - V.dim(); room = target_waste - w
            if room <= 0: continue
            K = kernels_single(H); qs = [q for q in K if K[q]]
            top = sorted(qs, key=lambda q: -len(K[q]))[:12]   # "super-vectors": low vectors with the largest kernels
            for _ in range(ncand):
                if time.time() - t0 > seconds: break
                pick = lambda: rng.choice(top) if rng.random() < .7 else rng.randrange(1, 128)
                if room >= 2 and rng.random() < .35:      # waste-2 planted product on super-vectors
                    a = pick(); b = pick()
                    if b == a: continue
                    z = rng.getrandbits(NO)
                else:                                      # waste-1: z(x)a already in H
                    a = rng.choice(top) if rng.random() < .7 else rng.choice(qs); z = rand_in(K[a], rng); b = pick()
                    if b == a: continue
                cand = ps + [(z, a, b)]
                Hc, pool, dc = state_eval(V, elems(cand), rng); tried += 1
                wc = Hc.dim() - V.dim()
                if wc > target_waste: continue
                newb.append((dc, -len(pool), wc, cand))
                if dc == 0 and wc == target_waste:
                    ch, dd = local_search(Hc, elems(cand), pool, rng, Hc.dim(), iters=2000)
                    print(f'  deficit 0 at waste {wc} after {tried} candidates ({time.time()-t0:.0f} s); completion span {dd}/{Hc.dim()}', flush=True)
                    if dd == Hc.dim():
                        sol = cand + ch
                        json.dump({'k': k, 'products': [[int(z), int(a), int(b)] for z, a, b in sol], 'waste': wc}, open(outp, 'w'))
                        print(f'  FOUND r = {len(sol)} (frontier {len(prods)}) -> {outp}', flush=True); return sol
        if not newb:
            beams = [(d0, start)]; continue
        newb.sort(key=lambda t: (t[0], t[1]))
        beams = [(d, c) for d, _, _, c in newb[:beam]]
        print(f'  [{time.time()-t0:.0f} s, {tried} tried] best deficit {newb[0][0]} at waste {newb[0][2]} (pool {-newb[0][1]})', flush=True)
        if all(len(c) - m0 >= target_waste for _, c in beams): beams = [(d0, start)]
    print(f'  no solution in {seconds} s ({tried} candidates)'); return None

def hyper(path, base, k, m0, seconds, seed, outp):
    """H = V + first m0 frontier products, spanned by zero-waste pairs (deficit 0), dim H odd. Look for a hyperplane
    S of H with V inside S that is spanned by pairs lying inside S -> r = dim(S)/2 = (dim H - 1)/2."""
    X, R, G, V = setup(path, base, k); prods = products_of(X, G); rng = random.Random(seed)
    planted = list(prods[:m0])
    H, pool, d = state_eval(V, [e for z, a, b in planted for e in (el(z, a), el(z, b))], rng)
    pool = list(dict.fromkeys(pool + planted)); w = H.dim() - V.dim()
    print(f'k {k}: m0 {m0} dim H {H.dim()} waste {w} deficit {d} pool {len(pool)} -> target r {(H.dim()-1)//2}', flush=True)
    # coordinates of each element modulo V, in a basis of H/V (w dims)
    Q = Span(); Qb = []
    Vc = V.copy()
    for z, a, b in pool:
        for e in (el(z, a), el(z, b)):
            r = Vc.fred(e)
            if Q.add(r): Qb.append(r)
    assert Q.dim() == w
    Qc = Span()
    for i, v in enumerate(Qb): Qc.add(v, 1 << i)
    def coord(e):
        r, c = Qc.fred(Vc.fred(e), 0, True); assert r == 0; return c
    PU = [(coord(el(z, a)), coord(el(z, b))) for z, a, b in pool]
    # fast path: C sampler for the functional f (loader_hyp.c), then check each candidate hyperplane
    import subprocess, os
    exe = os.path.join(os.path.dirname(outp) or '.', 'loader_hyp')
    if not os.path.exists(exe):
        subprocess.run(['gcc', '-O2', '-o', exe, '/home/user/kaggle-competitions/qcc/tools/loader_hyp.c'], check=True)
    txt = f'{len(pool)} {w}\n' + ''.join(f'{u:x} {v:x}\n' for u, v in PU)
    iters = int(seconds * 3e5)
    res = subprocess.run([exe, str(iters), str(seed)], input=txt, capture_output=True, text=True).stdout.split('\n')
    cands = sorted([(int(l.split()[1]), int(l.split()[0], 16)) for l in res if l.strip()], reverse=True)
    print('  best functionals (pairs inside):', [c for c, f in cands[:8]], flush=True)
    par = lambda x: bin(x).count('1') & 1
    for cnt, f in cands:
        inside = [pool[i] for i in range(len(pool)) if not par(f & PU[i][0]) and not par(f & PU[i][1])]
        S_all = span_of([e for z, a, b in inside for e in (el(z, a), el(z, b))])
        ok = S_all.dim() == H.dim() - 1 and all(S_all.has(v) for h, (v, c) in V.piv.items())
        print(f'   f with {cnt} pairs: span {S_all.dim()} contains V {ok}', flush=True)
        if not ok: continue
        for rep in range(6):
            ch, dd = local_search(H, [], inside, rng, H.dim() - 1, iters=3000)
            print(f'     pair basis attempt {rep}: {dd}/{H.dim()-1} with {len(ch)} pairs', flush=True)
            if dd == H.dim() - 1:
                json.dump({'k': k, 'products': [[int(z), int(a), int(b)] for z, a, b in ch], 'dimS': dd}, open(outp, 'w'))
                print(f'  FOUND r = {len(ch)} (frontier {len(prods)}) -> {outp}', flush=True); return ch
    return None
    t0 = time.time(); best = 0; tries = 0
    while time.time() - t0 < seconds:
        tries += 1
        # grow a subspace A of the w-dim quotient from whole pairs, cheapest first, until dim A = w - 1
        A = Span(); order = list(range(len(pool))); rng.shuffle(order)
        changed = True
        while A.dim() < w - 1 and changed:
            changed = False; bestc = None
            for i in order:
                u, v = PU[i]; s2 = A.copy(); g = s2.add(u) + s2.add(v)
                if g == 0: continue
                if A.dim() + g > w - 1: continue
                if bestc is None or g < bestc[0]: bestc = (g, i, s2)
                if g == 1 and rng.random() < .5: break
            if bestc: A = bestc[2]; changed = True
        if A.dim() != w - 1: continue
        inside = [pool[i] for i in range(len(pool)) if A.has(PU[i][0]) and A.has(PU[i][1])]
        S_all = span_of([e for z, a, b in inside for e in (el(z, a), el(z, b))] + [Vb for Vb in []])
        # S must contain V: check span(inside) + V == V + A-lift, and that span(inside) itself contains V
        if not all(S_all.has(v) for h, (v, c) in V.piv.items()):
            continue
        if S_all.dim() > best: best = S_all.dim()
        if S_all.dim() == H.dim() - 1:
            ch, dd = local_search(H, [], inside, rng, H.dim() - 1, iters=3000)
            print(f'  try {tries}: hyperplane with {len(inside)} pairs inside spanning {S_all.dim()}; pair basis {dd}/{H.dim()-1} with {len(ch)} pairs', flush=True)
            if dd == H.dim() - 1:
                json.dump({'k': k, 'products': [[int(z), int(a), int(b)] for z, a, b in ch], 'dimS': dd}, open(outp, 'w'))
                print(f'  FOUND r = {len(ch)} (frontier {len(prods)}) -> {outp}', flush=True); return ch
    print(f'  none in {seconds} s ({tries} hyperplanes); best span containing V {best}'); return None

if __name__ == '__main__':
    if sys.argv[4] == 'hyper':
        hyper(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]), sys.argv[8]); sys.exit()
    path, base, k, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    if mode == 'validate': validate(path, base, k, int(sys.argv[5]))
    if mode == 'search':
        search(path, base, k, int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8]), sys.argv[9])
