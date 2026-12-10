# own code (12-10, kaggle-notes #42): co-design of the L1 bank-decoder window and the L2 products of a type-B loader.
# Model (bank functions on the 152 full banks, Lin = const + 8 bank bits): the L1 qubits hold bank functions; a birth is
# one AND d = u&v (u, v in the current window W = span(Lin, alive)) plus free CX corrections (d -> u&v + h, h in W);
# a removal is a measurement whose phase fix is a quadratic form in the remaining window (CZ/Z), so any hyperplane of W
# keeping the still-needed space can go. Every birth must add a globally new direction (143 bank ANDs = dim Q).
#   phase 1  untargeted births (anchors first: quadratics of the bank bits, kept to the end so the teardown works)
#   phase 2  rank-1 targeted births u&v in P_init + V (P_init = pair spans of the first K products), found by
#            loader_detsearch.c (random u, kernel of the c x m matrix phi_k(u & w_l))
#   phase 3  products K+1..n: remove down to (G cap F_t) + anchors, then birth the missing factor directions exactly
#            (linear solve u&v + h = g, window ~90 dims)
#   teardown: the measured-away window needs a quadratic chain from Lin; 5 anchors + late chain vectors (born in
#            Quad(Lin + anchors) once there is room, kept to the end) or 6 anchors from the start
# usage: python3 -I loader_wdesign.py <fac_k.pkl> <K> <n_anchor> <seed> [order: nat|rand] [out.pkl]
#   env: LOADER_DS (detsearch binary), LOADER_NPAR (parallel searches), LOADER_STATE (cache of phases 1-2),
#        LOADER_LATE (late chain vectors, default 2), LOADER_ROOM, LOADER_LASTQ, LOADER_DEBUG
# results (12-10, own code; maoxin123 v4's k7 only read for the window shape: +82 / 26 L2 / slide / 31 L2 / -82, L1 re-made
#   per loader, alive L1 values re-based by CX): k1 95-product set fm_1_95_1_10 with K=27, 5 anchors, seed 5:
#   143 bank ANDs + x0x1x2 = 144 L1 (as the original) + 95 L2 = 239, at most 81+1 = 82 alive, 95/95 products in window,
#   removals all phase-fixable, teardown chain 90/90 (loader_wcheck.py).  k5 (r7_5_95_42_24): windows 95/95 but the
#   teardown chain fails with 5 anchors (no room for a 6th); K=28 with 6 anchors stalls in the first rank-1 search (m=34).
#   Not yet a circuit: partial bank (loader_pbank.py), writer, word change, W refit and the verifier remain.
import sys, pickle, random, subprocess, os, numpy as np
# 12-10 later: LOADER_ELL=<ell_k.pkl> (mask mk of the partial-bank functional ell*, from a zero-eps solution of the 35
#   x=0 equations) switches to 153-bit vectors: bit 152 = the value at the partial bank 152 (addresses 1216-1218). Targets are
#   lifted into H* = {(f, ell*(f))}; births must stay in H* (one more functional for detsearch; exact births get it from the
#   linear solve), so the chain realises ell* and the partial bank needs no word change.
ELL = os.environ.get('LOADER_ELL')
MK = pickle.load(open(ELL, 'rb'))['mk'] if ELL else None
NB = 153 if ELL else 152; FULL = (1 << NB) - 1
def lift(v):
    v &= (1 << 152) - 1
    return v | ((bin(v & MK).count('1') & 1) << 152) if ELL else v
def inH(v): return (not ELL) or lift(v) == v
DS = os.environ.get('LOADER_DS', './ds')
def tov(bits): return int(''.join(str(int(b)) for b in bits[::-1]), 2)

LIN = [FULL] + [tov([(b >> i) & 1 for b in range(NB)]) for i in range(8)]
class Ech:  # echelon with coefficient tracking over a list of generators
    def __init__(s): s.piv = {}; s.n = 0
    def red(s, v, c=0):
        while v:
            h = v.bit_length() - 1; p = s.piv.get(h)
            if p is None: break
            v ^= p[0]; c ^= p[1]
        return v, c
    def add(s, v):
        r, c = s.red(v, 1 << s.n); s.n += 1
        if r: s.piv[r.bit_length() - 1] = (r, c); return True
        return False
    def has(s, v): return s.red(v)[0] == 0
    def dim(s): return len(s.piv)
def span_of(vs):
    E = Ech(); [E.add(v) for v in vs]; return E
def annihilator(vs):
    """functionals phi (as ints) with parity(phi & t) = 0 for all t in span(vs)"""
    E = span_of(vs); B = [p[0] for p in E.piv.values()]
    M = np.array([[(b >> j) & 1 for j in range(NB)] for b in B], np.uint8)
    # nullspace of M (vectors x, M x = 0)
    A = M.copy(); r = 0; piv = []
    for col in range(NB):
        nz = np.nonzero(A[r:, col])[0]
        if len(nz) == 0: continue
        p = r + nz[0]; A[[r, p]] = A[[p, r]]
        for i in range(A.shape[0]):
            if i != r and A[i, col]: A[i] ^= A[r]
        piv.append(col); r += 1
        if r == A.shape[0]: break
    free = [j for j in range(NB) if j not in piv]; out = []
    for f in free:
        x = np.zeros(NB, np.uint8); x[f] = 1
        for i, pc in enumerate(piv):
            if A[i, f]: x[pc] = 1
        out.append(tov(x))
    return out
NPAR = int(os.environ.get('LOADER_NPAR', '3'))
def par_ds(inp_for, rng):
    import time
    ps = [subprocess.Popen([DS], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(NPAR)]
    for p in ps: p.stdin.write(inp_for(rng.randrange(1 << 30))); p.stdin.close()
    res = None
    while res is None:
        for p in ps:
            if p.poll() is not None:
                o = p.stdout.read().split()
                if o and o[0] == 'FOUND': res = o; break
                ps.remove(p)
                if not ps: res = ['NONE']
                break
        time.sleep(0.05)
    for p in ps:
        if p.poll() is None: p.kill()
    return res
def lin_solve(cols, g):
    """x with XOR_{i: x_i} cols[i] = g, or None"""
    E = Ech(); [E.add(c) for c in cols]
    r, c = E.red(g, 0)
    return None if r else c
class Design:
    def __init__(s, P, K, na, seed, cap=81):
        s.P = P; s.K = K; s.na = na; s.extra = int(os.environ.get('LOADER_LATE', '2')); s.rng = random.Random(seed); s.cap = cap; s.seed = seed
        s.alive = []      # list of [qid, value]
        s.ev = []; s.nq = 0; s.G = span_of(LIN); s.births = 0
    def W(s): return LIN + [v for _, v in s.alive]
    def birth(s, u, v, h):
        d = (u & v) ^ h; assert not s.G.has(d), 'not globally new'
        assert inH(d), 'birth leaves H*'
        s.G.add(d); q = s.nq; s.nq += 1; s.alive.append([q, d]); s.births += 1
        s.ev.append(('birth', q, u, v, h, d)); return d
    def rand_in(s, vs):
        x = 0
        for v in vs:
            if s.rng.random() < 0.5: x ^= v
        return x
    def untargeted(s, n, anchors_only=False):
        for _ in range(n):
            for tries in range(1000):
                base = LIN + ([] if not anchors_only else []) + [v for _, v in s.alive]
                u = s.rand_in(base); v = s.rand_in(base)
                if not s.G.has(u & v) and inH(u & v): s.birth(u, v, 0); break
            else: raise RuntimeError('untargeted birth failed')
    def targeted_init(s, Pinit, nt=1 << 34):
        T = LIN + Pinit + [v for _, v in s.alive]
        phi = annihilator(T)
        while True:
            Vn = span_of(s.W())
            if all(Vn.has(p) for p in Pinit): return
            w = s.W(); m = len(w); c = len(phi)
            assert m <= 128 and c <= 64, (m, c)
            inp = f'{m} {c} {nt} {s.rng.randrange(1 << 30)}\n' + ''.join(
                ' '.join('%x' % ((x >> (64 * j)) & ((1 << 64) - 1)) for j in range(3)) + '\n' for x in w + phi)
            out = par_ds(inp_for=lambda sd: f'{m} {c} {nt} {sd}\n' + inp.split('\n', 1)[1], rng=s.rng)
            if out[0] != 'FOUND': raise RuntimeError(f'detsearch failed m={m} c={c}')
            uc = int(out[1], 16) | (int(out[2], 16) << 64); vc = int(out[3], 16) | (int(out[4], 16) << 64)
            u = 0; v = 0
            for i in range(m):
                if uc >> i & 1: u ^= w[i]
                if vc >> i & 1: v ^= w[i]
            s.birth(u, v, 0); print(f'  targeted birth m={m} c={c} trials={out[5]}', flush=True)
    def remove_to(s, keep):
        """remove one alive qubit so that span(LIN+alive) still contains span(keep)"""
        Wl = s.W(); R = span_of(LIN + keep)
        # functional psi on W: vanishing on R, nonzero somewhere on alive
        # coordinates of alive values modulo R
        E = Ech()
        for p in R.piv.values(): E.add(p[0])
        cand = None
        rest = Ech(); [rest.add(p[0]) for p in R.piv.values()]
        # greedy: find alive qubits not needed: build span R then add alive one by one; those dependent are removable directly
        idx = []
        for j, (q, v) in enumerate(s.alive):
            if not rest.add(v): idx.append(j)
        # a qubit whose value is in R + span(other alive) with others spanning R: try direct
        for j in range(len(s.alive) - 1, -1, -1):
            others = LIN + [v for i, (_, v) in enumerate(s.alive) if i != j]
            S = span_of(others)
            if all(S.has(p[0]) for p in R.piv.values()):
                q, v = s.alive.pop(j); s.ev.append(('remove', q, v, [])); return
        # re-basis: psi with psi(R)=0, psi(LIN)=0
        phi = annihilator(LIN + keep)
        for f in phi:
            ones = [j for j, (_, v) in enumerate(s.alive) if bin(f & v).count('1') & 1]
            if ones: break
        else: raise RuntimeError('nothing removable')
        j0 = ones[0]; q0, v0 = s.alive[j0]; cx = []
        for j in ones[1:]:
            s.alive[j][1] ^= v0; cx.append((q0, s.alive[j][0]))
        s.alive.pop(j0); s.ev.append(('remove', q0, v0, cx))
        S = span_of(s.W()); assert all(S.has(p[0]) for p in R.piv.values())
    def exact_birth(s, g):
        w = s.W(); m = len(w)
        for tries in range(200):
            u = s.rand_in(w)
            cols = [u & x for x in w] + w
            x = lin_solve(cols, g)
            if x is None: continue
            v = 0; h = 0
            for i in range(m):
                if x >> i & 1: v ^= w[i]
                if x >> (m + i) & 1: h ^= w[i]
            assert (u & v) ^ h == g
            s.birth(u, v, h); return
        raise RuntimeError('exact birth failed')
    def run(s, order):
        P = s.P; n = len(order); K = s.K
        # special L1 (x0x1x2) is the 82nd qubit, not in this model; anchors
        st = os.environ.get('LOADER_STATE')
        if st and os.path.exists(st):
            s.alive, s.ev, s.nq, s.births = pickle.load(open(st, 'rb')); s.G = span_of(LIN + [e[5] for e in s.ev if e[0] == 'birth'])
            print('loaded build-up state', st, flush=True)
        else:
            if os.environ.get('LOADER_GREEDY_ANCHORS'):   # 12-10: anchors maximising dim Quad(Lin + anchors) (teardown margin)
                for _ in range(s.na):
                    best = None; base = LIN + [v for _, v in s.alive]
                    for _t in range(150):
                        u_, v_ = s.rand_in(base), s.rand_in(base); d = u_ & v_
                        if s.G.has(d) or not inH(d): continue
                        V5 = base + [d]; qd = span_of(V5 + [a & b for i_, a in enumerate(V5) for b in V5[i_ + 1:]]).dim()
                        if best is None or qd > best[0]: best = (qd, u_, v_)
                    s.birth(best[1], best[2], 0); print('  greedy anchor, dim Quad', best[0], flush=True)
            else: s.untargeted(s.na)
            Pinit = [P[i][j] for i in order[:K] for j in (0, 1)]
            p = span_of(LIN + Pinit).dim() - 9
            nw = s.cap - p - s.na
            print(f'K={K} p={p} anchors={s.na} wastes={nw}', flush=True)
            if nw < 0: raise RuntimeError('P_init too large')
            s.untargeted(nw)
            s.targeted_init(Pinit)
            if st: pickle.dump((s.alive, s.ev, s.nq, s.births), open(st, 'wb'))
        assert len(s.alive) <= s.cap, len(s.alive)
        for i in order[:K]: s.ev.append(('prod', i))
        anchors = [e[5] for e in s.ev if e[0] == 'birth'][:s.na]   # fixed vectors (kept for the teardown chain)
        V5 = LIN + anchors; QA = [p_[0] for p_ in span_of(V5 + [a & b for i_, a in enumerate(V5) for b in V5[i_ + 1:]]).piv.values()]
        maxw = len(s.alive)
        for t in range(K, n):
            i = order[t]
            Ft = [P[j][k] for j in order[t:] for k in (0, 1)]
            for g in (P[i][0], P[i][1], P[i][0] ^ P[i][1]):
                S = span_of(s.W())
                if S.has(g): continue
                # needed now: G cap F_t
                need = intersect(s.G, Ft)
                keep = need + anchors
                # teardown helper: also keep the part of the window inside Quad(Lin + anchors) while there is room
                qa = intersect(span_of(s.W()), QA)
                if span_of(LIN + keep + qa).dim() - 9 <= s.cap - 1: keep = keep + qa
                if len(s.alive) >= s.cap and span_of(LIN + keep).dim() - 9 >= s.cap:
                    raise RuntimeError(f'window full at product #{t}: need {len(need)} + anchors -> {span_of(LIN + keep).dim() - 9} >= cap {s.cap}')
                while len(s.alive) >= s.cap: s.remove_to(keep)
                # last birth of the whole schedule: give it a quadratic-chain representative q in (W + g) cap Quad(Lin + anchors)
                # (same window, so the product still fits) and keep q for the teardown chain
                if os.environ.get('LOADER_LASTQ') and s.G.dim() - 9 == 142 and len(anchors) < s.na + s.extra:
                    Wl = s.W(); cand = intersect(span_of(Wl + [g]), QA); Wsp = span_of(Wl)
                    qs = [x for x in cand if not Wsp.has(x)]
                    print('  last-birth check: dim(W cap QA)', len(intersect(Wsp, QA)), 'dim((W+g) cap QA)', len(cand), 'dim QA', len(QA), 'dim W', Wsp.dim(), flush=True)
                    if qs:
                        q = qs[0]; s.exact_birth(q); anchors.append(q)
                        print(f'  last birth as a chain vector at product #{t} (anchors {len(anchors)})', flush=True); continue
                # 12-10 (LOADER_CHAINQ, 153-bit mode): any birth may be a chain vector q in (W + g) cap Quad(Lin + anchors)
                # (q = g + w, so the window still gets g and G + q = G + g); q is kept to the end as one more anchor
                if os.environ.get('LOADER_CHAINQ') and len(anchors) < s.na + int(os.environ.get('LOADER_CHAINQ')):
                    nd = span_of(LIN + need + anchors).dim() - 9
                    if os.environ.get('LOADER_DEBUG'): print('  chainq-nd t', t, nd, flush=True)
                    if nd <= s.cap - int(os.environ.get('LOADER_ROOM', '4')):
                        Wsp = span_of(s.W()); cand = [x for x in intersect(span_of(s.W() + [g]), QA) if not Wsp.has(x)]
                        if os.environ.get('LOADER_DEBUG'): print('  chainq t', t, 'dim W', Wsp.dim(), 'dim W+QA', span_of(s.W() + QA).dim(), 'dim W cap QA', len(intersect(Wsp, QA)), 'cand', len(cand), flush=True)
                        if cand:
                            s.exact_birth(cand[0]); anchors.append(cand[0])
                            V5 = LIN + anchors; QA = [p_[0] for p_ in span_of(V5 + [a & b for i_, a in enumerate(V5) for b in V5[i_ + 1:]]).piv.values()]
                            print(f'  chain birth at product #{t} (anchors {len(anchors)}, dim QA {len(QA)})', flush=True); continue
                s.exact_birth(g)
            S = span_of(s.W()); assert S.has(P[i][0]) and S.has(P[i][1])
            s.ev.append(('prod', i)); maxw = max(maxw, len(s.alive))
            # late anchors: once there is room, birth extra quadratic-chain vectors (in Quad(Lin + anchors), not yet in G)
            # and keep them, so that the final window can be measured away (teardown chain)
            if len(anchors) < s.na + s.extra and t + 1 < n:
                Fn = [P[j][k] for j in order[t + 1:] for k in (0, 1)]
                need = intersect(s.G, Fn)
                nd = span_of(LIN + need + anchors).dim() - 9
                if os.environ.get('LOADER_DEBUG'): print('  t', t, 'need+anchors', nd, 'G', s.G.dim() - 9, flush=True)
                if nd <= s.cap - int(os.environ.get("LOADER_ROOM", "4")) and t >= int(os.environ.get('LOADER_TMIN', '0')):
                    # q must lie in (W + F) so that (G + q) cap F stays inside the window
                    cand = intersect(span_of(s.W() + Fn), QA)
                    q = None
                    for _ in range(200):
                        x = s.rand_in(cand)
                        if not s.G.has(x) and inH(x): q = x; break
                    if os.environ.get('LOADER_DEBUG'): print('  late-anchor candidates', len(cand), 'q', q is not None, flush=True)
                    if q is not None:
                        Wsp = span_of(s.W())
                        keep = [v for v in intersect(s.G, Fn + [q]) if Wsp.has(v)] + need + anchors
                        while len(s.alive) >= s.cap: s.remove_to(keep)
                        s.exact_birth(q); anchors.append(q)
                        V5 = LIN + anchors; QA = [p_[0] for p_ in span_of(V5 + [a & b for i_, a in enumerate(V5) for b in V5[i_ + 1:]]).piv.values()]
                        print(f'  late anchor born after product #{t} (anchors {len(anchors)})', flush=True)
            # shed what is no longer needed (lazily: only when at cap)
        s.maxw = maxw; s.anchors = anchors
        return s
def intersect(G, vs):
    """basis of span(G) cap span(vs) (G an Ech)"""
    # Zassenhaus-lite: for each v in span(vs) reduce by G; dependencies give intersection
    E = Ech(); out = []
    Gb = [p[0] for p in G.piv.values()]
    # stack: vectors (v, v) for vs and (g, 0) for G in a 2*NB-bit space
    Z = Ech()
    for g in Gb: Z.add(g << NB)
    vecs = []
    for v in vs:
        r, _ = Z.red((v << NB) | v)
        if r >> NB: Z.add(r)
        else:
            if r: vecs.append(r)
    I = span_of(vecs)
    return [p[0] for p in I.piv.values()]
if __name__ == '__main__':
    R = pickle.load(open(sys.argv[1], 'rb')); K = int(sys.argv[2]); na = int(sys.argv[3]); seed = int(sys.argv[4])
    mode = sys.argv[5] if len(sys.argv) > 5 else 'nat'
    P = [(lift(tov(R['alpha'][i])), lift(tov(R['beta'][i]))) for i in range(len(R['S']))]
    order = list(range(len(P)))
    if mode == 'rand': random.Random(seed).shuffle(order)
    D = Design(P, K, na, seed).run(order)
    print('births', D.births, 'max alive', D.maxw, 'final alive', len(D.alive))
    if len(sys.argv) > 6: pickle.dump(dict(order=order, ev=D.ev, K=K, na=na, seed=seed, births=D.births, anchors=D.anchors), open(sys.argv[6], 'wb'))
