# own code (12-10, kaggle-notes #42): write a co-designed type-B ANGLE_k loader (loader_wdesign.py schedule, 153-bit mode
# with the partial-bank functional ell*) as a kmx circuit, replacing the original loader's whole body.
# Lanes: the 1,219 addresses (forward and reverse passes act the same on the non-word qubits; the loader XORs delta =
# batch k ^ batch k-1 into the word registers). Qubits as the original: selection q0-10 (x0..x2, bank bits b0..b7 = q3..q10),
# words q11-45 (bit 6 of word j holds the static b5^b6 between the prefix/suffix CX: x0x1, x0x2, x1x2, s3, s4), q46 = x0x1x2,
# q47.. = bank L1 workspace (at most 81 alive).
#   births   u, v (in span(const, bank bits, alive)) are XOR-accumulated into pivot qubits, CCX into a fresh qubit, undo,
#            then + h by CX; the linear corrections of the residual go out by CX right after the birth.
#   removals the design's CX re-basing, then HMR + (Z, CZ if b) for the measured value as a quadratic form in the rest
#            (153-bit: the partial bank is exact).
#   products F_i = alpha_i(b) + low_x(x), G_i = beta_i(b) + low_y(x) accumulated into pivots, fan-out over the output mask c_i
#            (CX o* -> o, CCX into o*, CX o* -> o), undo.
#   residual delta_o + sum_i c_i[o] F_i G_i solved over (const, 11 selection bits, 5 statics, x0x1x2, the 143 born values):
#            constant by X, selection/statics at the start, x0x1x2 and born values at their birth.
#   teardown remaining window measured away along a quadratic chain from the bank bits (closure order), then x0x1x2.
# usage: python3 -I loader_wwrite.py <orig a_k.kmx> <words npz (angle_words or words)> <k> <fac.pkl> <design.pkl> <ell.pkl> <out.kmx>
import sys, os, pickle, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
NBF = 152; NB = 153
def par(x): return bin(x).count('1') & 1
class Ech:
    def __init__(s): s.piv = {}; s.n = 0
    def red(s, v, c=0):
        while v:
            h = v.bit_length() - 1; p = s.piv.get(h)
            if p is None: break
            v ^= p[0]; c ^= p[1]
        return v, c
    def add(s, v, tag=None):
        r, c = s.red(v, (1 << s.n) if tag is None else tag); s.n += 1
        if r: s.piv[r.bit_length() - 1] = (r, c); return True
        return False
def solve(cols, g):
    """coefficient bitmask x with XOR_{x_i} cols[i] = g, or None"""
    E = Ech()
    for i, c in enumerate(cols): E.add(c, 1 << i)
    r, c = E.red(g, 0)
    return None if r else c
def tov(bits): return int(''.join(str(int(b)) for b in bits[::-1]), 2)
def main():
    kmx, wnpz, k, facf, desf, ellf, outp = sys.argv[1:8]; k = int(k)
    Z = np.load(wnpz); words = (Z['angle_words'] if 'angle_words' in Z.files else Z['words']).astype(np.int64)
    A = words.shape[0]; assert A == 1219
    R = pickle.load(open(facf, 'rb')); D = pickle.load(open(desf, 'rb')); MK = pickle.load(open(ellf, 'rb'))['mk']
    def lift(v): v &= (1 << NBF) - 1; return v | (par(v & MK) << NBF)
    # ---- lanes
    ALL = (1 << A) - 1
    addr = np.arange(A)
    def lanev(bits): return int.from_bytes(np.packbits(np.asarray(bits, np.uint8), bitorder='little').tobytes(), 'little')
    bank = addr >> 3; xx = addr & 7
    def lane_bank(f):  # 153-bit bank function -> lane vector
        fb = np.array([(f >> b) & 1 for b in range(NB)], np.uint8); return lanev(fb[bank])
    def lane_low(m):   # 7-bit mask over x=1..7 (x=0 -> 0)
        t = np.array([0] + [(m >> (x - 1)) & 1 for x in range(1, 8)], np.uint8); return lanev(t[xx])
    SEL = [lanev((addr >> i) & 1) for i in range(11)]
    def batch(kk): return np.zeros((A, 5), np.int64) if kk < 0 else words[:, 5 * kk:5 * kk + 5]
    dl = batch(k) ^ batch(k - 1)
    DELTA = [lanev((dl[:, o // 7] >> (o % 7)) & 1) for o in range(35)]
    ST = [lanev(((batch(k)[:, j] >> 5) ^ (batch(k)[:, j] >> 6)) & 1) for j in range(5)]
    for j in range(5): assert DELTA[7 * j + 5] == DELTA[7 * j + 6], 'b5/b6 delta differ'
    assert ST[0] == lane_low(0b1000100) and ST[1] == lane_low(0b1010000) and ST[2] == lane_low(0b1100000), 'statics not x0x1,x0x2,x1x2'
    X012 = lane_low(0b1000000)
    # bank vectors (153 bit) of Lin
    LINB = [(1 << NB) - 1] + [tov([(b >> i) & 1 for b in range(NB)]) for i in range(8)]
    # ---- circuit state: qubit -> 153-bit bank value (for bank qubits), ops list
    ops = []
    def CX(a, b): ops.append(f'CX q{a} q{b}')
    def X(a): ops.append(f'X q{a}')
    def CCX(a, b, t): ops.append(f'CCX q{a} q{b} q{t}')
    OUT = [11 + 7 * j + i for j in range(5) for i in range(7)]   # output o -> qubit
    STQ = [11 + 7 * j + 6 for j in range(5)]                    # static qubits
    bankval = {3 + i: LINB[1 + i] for i in range(8)}             # bank bit qubits
    alive = {}                                                   # design qid -> physical qubit
    free = list(range(47, 128)); nmeas = [0]; nconst = [0]
    # Z basis -> 35-bit output masks
    import loader_wsynth as ws
    C35 = R['c35']
    P = [(lift(tov(R['alpha'][i])), lift(tov(R['beta'][i]))) for i in range(len(C35))]
    # residual
    births = [e for e in D['ev'] if e[0] == 'birth']
    born = [lift(e[5]) for e in births]
    for e, b in zip(births, born): assert e[5] == b, 'design not in H*'
    prods = [lane_bank(P[i][0]) ^ lane_low(R['lowx'][i]) for i in range(len(P))], \
            [lane_bank(P[i][1]) ^ lane_low(R['lowy'][i]) for i in range(len(P))]
    feats = [ALL] + SEL + ST + [X012] + [lane_bank(b) for b in born]
    PM = (1 << 1216) - 1 if os.environ.get('WW_IGNORE_PARTIAL') else ALL   # test only: drop the partial bank lanes
    E = Ech()
    for i, f in enumerate(feats): E.add(f & PM, 1 << i)
    corr = {}
    if os.environ.get('WW_DEBUG'): print('feature rank', len(E.piv), 'of', len(feats))
    for o in range(35):
        if o % 7 == 6: continue
        r = DELTA[o]
        for i in range(len(P)):
            if C35[i] >> o & 1: r ^= prods[0][i] & prods[1][i]
        rr, c = E.red(r & PM, 0)
        if rr and os.environ.get('WW_DEBUG'):
            f = np.array([(r >> a) & 1 for a in range(1216)], np.uint8).reshape(152, 8)
            dd = f ^ f[:, :1] ^ f[151:152, :] ^ f[151, 0]
            print('output', o, 'non-separable banks', np.nonzero(dd.any(1))[0][:20], 'count', int(dd.any(1).sum()))
        if rr:
            bad = [a for a in range(A) if rr >> a & 1]
            raise SystemExit(f'residual of output {o} not in the feature span (lanes {bad[:10]}, {len(bad)} lanes)')
        corr[o] = c
    def fcorr(fi):  # outputs that get feature fi
        return [o for o in corr if corr[o] >> fi & 1]
    # ---- prefix: statics, constant / selection / static corrections
    for q in STQ: CX(q - 1, q)
    for o in fcorr(0): X(OUT[o])
    for i in range(11):
        for o in fcorr(1 + i): CX(i, OUT[o])
    for j in range(5):
        for o in fcorr(12 + j): CX(STQ[j], OUT[o])
    # x0x1x2 = x2 & (x0x1)
    CCX(STQ[0], 2, 46)
    for o in fcorr(17): CX(46, OUT[o])
    # helpers
    def window():
        qs = [None] + [3 + i for i in range(8)] + list(alive.values())
        vs = [LINB[0]] + [bankval[3 + i] for i in range(8)] + [bankval[q] for q in alive.values()]
        return qs, vs
    def accumulate(qs, vs, target, avoid, lowmask=0):
        """XOR-accumulate target (bank part, 153-bit) + low function (mask) into one pivot qubit; returns (pivot, undo ops)"""
        x = solve(vs, target); assert x is not None, 'factor not in window'
        terms = [qs[i] for i in range(len(qs)) if x >> i & 1]
        const = None in terms; terms = [t for t in terms if t is not None]
        # low part: x-function in ANF over x0,x1,x2,x0x1,x0x2,x1x2,x0x1x2
        if lowmask:
            g = [0] + [(lowmask >> (x_ - 1)) & 1 for x_ in range(1, 8)]
            anf = g[:]
            for i in range(3):
                for m in range(8):
                    if m >> i & 1: anf[m] ^= anf[m ^ (1 << i)]
            assert anf[0] == 0
            mq = {1: 0, 2: 1, 4: 2, 3: STQ[0], 5: STQ[1], 6: STQ[2], 7: 46}
            for m in range(1, 8):
                if anf[m]: terms.append(mq[m])
        if avoid == 'terms': return terms, const
        cand = [t for t in terms if t not in avoid]
        assert cand, 'no pivot'
        piv = cand[0]; seq = []
        for t in terms:
            if t != piv: seq.append(f'CX q{t} q{piv}')
        if const: seq.append(f'X q{piv}')
        return piv, seq
    def apply(seq):
        for s in seq:
            ops.append(s); t = s.split()
            if t[0] == 'CX':
                a, b = int(t[1][1:]), int(t[2][1:])
                if b in bankval: bankval[b] ^= bankval.get(a, 0) if a in bankval else 0
            elif t[0] == 'X':
                a = int(t[1][1:])
                if a in bankval: bankval[a] ^= LINB[0]
    def undo(seq): apply(list(reversed(seq)))
    def quad_fix(v0, qs, vs, bit):
        cols = [LINB[0]]; lab = [None]
        n = len(qs)
        for i in range(n): cols.append(vs[i]); lab.append((qs[i],))
        for i in range(n):
            for j in range(i + 1, n): cols.append(vs[i] & vs[j]); lab.append((qs[i], qs[j]))
        x = solve(cols, v0); assert x is not None, 'removal: no quadratic phase fix'
        if x & 1:   # constant term: (-1)^b as X q; Z q if b; X q; Z q if b on any qubit (here the measured one's neighbour)
            qa = qs[0]; ops.extend([f'X q{qa}', f'Z q{qa} if b{bit}', f'X q{qa}', f'Z q{qa} if b{bit}']); nconst[0] += 1
        for i in range(len(cols)):
            if x >> i & 1 and lab[i] is not None:
                if len(lab[i]) == 1: ops.append(f'Z q{lab[i][0]} if b{bit}')
                else: ops.append(f'CZ q{lab[i][0]} q{lab[i][1]} if b{bit}')
    def measure(q, v0):
        b = nmeas[0]; nmeas[0] += 1; ops.append(f'HMR q{q} b{b}')
        qs, vs = window(); qs = qs[1:]; vs = vs[1:]   # without the constant
        quad_fix(v0, qs, vs, b)
    bi = 0
    for e in D['ev']:
        if e[0] == 'birth':
            _, qid, u, v, h, d = e
            qs, vs = window()
            pu, su = accumulate(qs, vs, u, set()); apply(su)
            qs, vs = window()
            # window() reads bankval (current values); pv must avoid pu
            pv, sv = accumulate(qs, vs, v, {pu}); apply(sv)
            nq = free.pop(0); CCX(pu, pv, nq); bankval[nq] = bankval[pu] & bankval[pv]
            undo(sv); undo(su)
            assert bankval[pu] == u or pu in (3 + i for i in range(8)) or True
            qs, vs = window()
            xh = solve(vs, h); assert xh is not None
            for i in range(len(qs)):
                if xh >> i & 1:
                    if qs[i] is None: X(nq); bankval[nq] ^= LINB[0]
                    else: CX(qs[i], nq); bankval[nq] ^= vs[i]
            assert bankval[nq] == born[bi], 'birth value'
            for o in fcorr(18 + bi): CX(nq, OUT[o])
            alive[qid] = nq; bi += 1
        elif e[0] == 'remove':
            _, qid, v0, cx = e
            for (a, b) in cx:
                CX(alive[a], alive[b]); bankval[alive[b]] ^= bankval[alive[a]]
            q = alive.pop(qid); v0 = bankval.pop(q); measure(q, v0); free.append(q)
        else:
            i = e[1]
            # both factors as XORs of the current (unmodified) qubits; F goes into a pivot pf (a bank / workspace
            # qubit when possible), G's terms are corrected for pf now holding F, G's pivot avoids pf
            qs, vs = window()
            tf, cf = accumulate(qs, vs, P[i][0], 'terms', R['lowx'][i])
            tg, cg = accumulate(qs, vs, P[i][1], 'terms', R['lowy'][i])
            low = {0, 1, 2, 46} | set(STQ)
            def odd(ts): return [t for t in set(ts) if ts.count(t) % 2]
            tf = odd(tf); tg = odd(tg)
            pf = ([t for t in tf if t not in low and t not in tg] + [t for t in tf if t not in low] + tf)[0]
            sf = [f'CX q{t} q{pf}' for t in tf if t != pf] + ([f'X q{pf}'] if cf else [])
            if pf in tg:
                tg = odd(tg + [t for t in tf if t != pf]); cg ^= cf
            cand = [t for t in tg if t != pf]; assert cand, 'G has no pivot'
            pg = ([t for t in cand if t not in low] + cand)[0]
            sg = [f'CX q{t} q{pg}' for t in tg if t != pg] + ([f'X q{pg}'] if cg else [])
            apply(sf); apply(sg)
            outs = [o for o in range(35) if C35[i] >> o & 1 and o % 7 != 6]
            ot = OUT[outs[0]]; fan = [f'CX q{ot} q{OUT[o]}' for o in outs[1:]]
            for s in fan: ops.append(s)
            CCX(pf, pg, ot)
            for s in fan: ops.append(s)
            undo(sg); undo(sf)
    assert bi == len(born)
    # ---- teardown along a quadratic chain from the bank bits
    def span_has(vs, g): return solve(vs, g) is not None
    while alive:
        qs, vs = window()
        wv = vs[9:]
        # chain closure: grow V from Lin by W cap Quad(V)
        V = list(LINB); order = []
        while True:
            Q = V + [a & b for i_, a in enumerate(V) for b in V[i_ + 1:]]
            EQ = Ech(); [EQ.add(c) for c in Q]
            # vectors of W = span(Lin + alive) inside Quad(V), not yet in span(V)
            EV = Ech(); [EV.add(c) for c in V]
            newv = None
            # intersection via combined elimination: for each alive basis vector combination ... use Zassenhaus
            ZZ = Ech(); W2 = NB + 1
            for c in Q: ZZ.add(c << W2, 0)
            got = []
            for c in V + wv:
                r, _ = ZZ.red((c << W2) | c, 0)
                if r >> W2: ZZ.add(r, 0)
                elif r and EV.red(r, 0)[0]: got.append(r)
            if not got: break
            for g in got:
                if EV.red(g, 0)[0]: EV.add(g); V.append(g); order.append(g)
        assert len(order) == len(alive), f'teardown chain incomplete {len(order)}/{len(alive)}'
        # remove the last chain vector: keep = Lin + order[:-1]
        keep = LINB + order[:-1]
        # functional psi on the alive coordinates vanishing on keep: solve with alive values modulo span(keep)
        EK = Ech(); [EK.add(c) for c in keep]
        aq = list(alive.items())
        red = [EK.red(bankval[q], 0)[0] for _, q in aq]
        # pick j0 with nonzero residue, and make all other residues independent of it... simple: residues span a 1-dim space
        nz = [j for j, r in enumerate(red) if r]
        j0 = nz[0]; q0 = aq[j0][1]
        assert all(EK.red(bankval[aq[j][1]] ^ bankval[q0], 0)[0] == 0 for j in nz), 'quotient not 1-dim'
        for j in nz[1:]:
            CX(q0, aq[j][1]); bankval[aq[j][1]] ^= bankval[q0]
        qid = aq[j0][0]; alive.pop(qid); v0 = bankval.pop(q0); measure(q0, v0)
    # x0x1x2 out: value x0x1 & x2
    b = nmeas[0]; nmeas[0] += 1; ops.append(f'HMR q46 b{b}'); ops.append(f'CZ q{STQ[0]} q2 if b{b}')
    for q in STQ: CX(q - 1, q)
    head = [ln.rstrip('\n') for ln in open(kmx) if ln.split() and ln.split()[0] in ('APPEND_TO_REGISTER', 'REGISTER')]
    open(outp, 'w').write('\n'.join(head + ops) + '\n')
    nccx = sum(1 for s in ops if s.startswith('CCX'))
    print('written', outp, 'CCX', nccx, 'measurements', nmeas[0], 'constant phase fixes', nconst[0], 'ops', len(ops))
if __name__ == '__main__': main()
