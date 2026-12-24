"""(own, invsqrt I-own v2) Circuit of the centred signed-digit Horner of inv_own_pm.py (100% our code; kickmix
primitives iadd/isub, lookup, unary iteration, rotations, multi_controlled_x are used as parts).

Differences against inv_own_build.py (v1):
  pm     every Horner row is "if t_i: R -= A else R += A" = CX(t_i -> R); R += A; CX(t_i -> R): a plain adder
         instead of a controlled one (the controlled adder costs ~ +24 Toffoli per row).
  split  (always on) level k rows touch only lo = the low b_k bits of R_k plus one carry qubit vb; the lookup loads
         lo+vb with L = C_k mod 2^b (+2^b if needed) so that L + S stays in [0, 2^(b+1)) for every signed row sum S,
         and hi with (C_k - L) >> b; after the rows hi += vb.
  nshift normalisation by a controlled shift (22-a CSWAPs, the top a bits are known 0) instead of a rotation (22).
  pad    allocate the 10 shift-extension qubits before the Horner and zero-pad short row offsets with them, so the
         library adder can use the offset as workspace (smaller clean workspace at the level-0 peak)
  gadd   own ripple adder for every Horner row and carry: AND carries by init_and, uncomputed by measurement
         (del_and), len(target)-1 Toffoli even when the offset is short (no padding qubits needed)
  pcell  choose the split b from the per-cell range of the row sums (smaller b where the global range is wider)
  mflag  clear the normalisation flags by X measurement + conditional multi-controlled Z (executed in half the shots)
  qmax=N kickmix builder qubit limit (the library then trades workspace for Toffolis).
Best measured (12-24, v2c): K=9 p=2 F=8 20 29 lowcut 37 'nshift gadd mflag tab=J37.npy' (tables from the own joint
per-cell search of C0/C1/C2 against the exact verifier error, scratchpad py/jopt.py): verifier PASS on every x x 2 shots,
score 190,148.1, Q 105, mean Toffoli 1,571.0 (max 1,582), 34 rotations, worst 0.865 (sha dbfef39a...).
Earlier (12-24, v2b): K=9 p=2 F=8 20 29 lowcut 37 'nshift gadd tab=Ctuned_8_20_29_37.npy' (tables from the
own per-cell C1/C2 tuning, scratchpad py/tune.py): verifier PASS on every x x 2 shots, 0 failures, score 192,150.4,
Q 105, Toffoli 1,586, 34 rotations, worst 0.914 (sha b3087ba2...).
Earlier (12-24): K=9 p=2 F=8 20 29 lowcut 38 'nshift': organiser's verifier PASS on every x x 2 shots,
  Q 106, Toffoli 1,840, T 1, rotations 35, score 222,508 (v1: 318,192).
usage: python3.13 -I inv_own_build2.py <kickmix dir> K p F_p .. F_0 lowcut out.kmb [options]
"""
import sys, os
KM = sys.argv[1]
sys.path[:0] = [KM, os.path.dirname(os.path.abspath(__file__))]
import numpy as np
import kickmix as km
import inv_own_horner as HM
import inv_own_pm as PM

PM.use()
K, P = int(sys.argv[2]), int(sys.argv[3])
F = list(map(int, sys.argv[4:5 + P]))[::-1]
LOWCUT = int(sys.argv[5 + P]); OUT = sys.argv[6 + P]; OPT = set(sys.argv[7 + P:])
NT = 22 - K
C = HM.recenter(K, P, F, PM.fit_tables(K, P, F))
for o in OPT:
    if o.startswith('tab='):                 # tables tuned offline (.npy of the C array, e.g. per-cell tuned C1/C2)
        C = np.load(o[4:], allow_pickle=False).astype(np.int64)

# ---------- classical layout from the exact model ----------
M = np.arange(1 << 20, 1 << 22, dtype=np.int64)
A_ = M >> NT
LV = PM.horner(K, P, F, C, M, want_levels=True)
WID = {k: int(LV[k].max()).bit_length() for k in range(P + 1)}
WID[0] = max(WID[0], F[0] + 1)
assert int(LV[0].max()) < (1 << (F[0] + 1))
cells = np.arange(1 << (K - 2), 1 << K)
SPL = {}                                    # k -> (b, L[a], hi_init[a])
for k in range(P):
    S = LV[k] - C[k][A_]
    pneg, ppos = int(-S.min()), int(S.max())
    if 'pcell' in OPT:                       # per-cell range of the row sum (only the final sum must fit)
        pn = np.zeros(1 << K, dtype=np.int64); pp = np.zeros(1 << K, dtype=np.int64)
        np.maximum.at(pn, A_, -S); np.maximum.at(pp, A_, S)
        pneg, ppos = pn[cells], pp[cells]
    for b in range(1, WID[k]):
        Ck = C[k][cells]
        r = Ck & ((1 << b) - 1)
        L = np.where(r >= pneg, r, r + (1 << b))
        if (L + ppos < (1 << (b + 1))).all() and (L >= pneg).all() and (Ck >= L).all():
            Lf = np.zeros(1 << K, dtype=np.int64); Lf[cells] = L
            H = np.zeros(1 << K, dtype=np.int64); H[cells] = (Ck - L) >> b
            SPL[k] = (b, Lf, H)
            break
    assert k in SPL, k
# trim: top bits of R0 that are the same constant for every M are not kept during the Horner (arithmetic mod 2^n is
# exact on the low bits); they are re-created as fresh constant qubits only for the shift and the rotations.
TRIM = []
if 'trim' in OPT:
    for j in range(WID[0] - 1, SPL[0][0], -1):
        bj = (LV[0] >> j) & 1
        if bj.min() != bj.max(): break
        TRIM.append(int(bj[0]))
    TRIM = TRIM[::-1]                         # constant values of bits WID0-len(TRIM) .. WID0-1 (little endian)
    b0, L0, H0 = SPL[0]
    SPL[0] = (b0, L0, H0 & ((1 << (WID[0] - b0 - len(TRIM))) - 1))
    print('trim: constant top bits of R0 (little endian):', TRIM)

# split0=b1: level 0 in two phases.  Phase 1 adds every row's bits < b1 into (lowx[:b1] + a w-bit counter CNT);
# phase 2 adds the bits >= b1 into lowx[b1:] (mod 2^(22-b1)), then lowx[b1:] += CNT.  Exact because
# floor((L+S)/2^b1) = (L>>b1) - B + sum(+-(A>>b1)) + floor((L%2^b1 + B 2^b1 + sum(+-(A%2^b1)))/2^b1).
SP0 = [int(o[7:]) for o in OPT if o.startswith('split0=')]
SP0 = SP0[0] if SP0 else None
if SP0:
    b1 = SP0; T_ = M & ((1 << NT) - 1); R1_ = LV[1]
    Sx = np.zeros_like(M)
    for i, sh in PM.rows(K, P, F, 0):
        part = (R1_ >> sh) & ((1 << b1) - 1); Sx += np.where(((T_ >> i) & 1) == 1, -part, part)
    smn = np.full(1 << K, 1 << 40, dtype=np.int64); smx = np.full(1 << K, -(1 << 40), dtype=np.int64)
    np.minimum.at(smn, A_, Sx); np.maximum.at(smx, A_, Sx)
    Lc = SPL[0][1]; lm = Lc & ((1 << b1) - 1)
    B0 = np.maximum(0, -((lm + smn) >> b1))            # smallest B >= 0 with lm + B 2^b1 + smin >= 0
    top = lm + B0 * (1 << b1) + smx
    W0 = int(top[cells].max()).bit_length() - b1
    B0[~np.isin(np.arange(1 << K), cells)] = 0
    MIDV = ((Lc >> b1) - B0) & ((1 << (SPL[0][0] + 1 - b1)) - 1)
    print(f'split0: b1={b1} counter bits {W0}')
bld = km.CircuitBuilder()
for o in OPT:
    if o.startswith('qmax='):
        bld.set_max_qubits(int(o[5:]))
if 'peak' in OPT:                              # per-stage peak of live qubits (own bookkeeping around the builder)
    class _PB:
        def __init__(s_, b): s_.b = b; s_.live = 22; s_.stage = 'norm'; s_.pk = {}
        def __getattr__(s_, n): return getattr(s_.b, n)
        def _note(s_): s_.pk[s_.stage] = max(s_.pk.get(s_.stage, 0), s_.live)
        def alloc_qubits(s_, n, *a, **kw): s_.live += n; s_._note(); return s_.b.alloc_qubits(n, *a, **kw)
        def free(s_, qs, *a, **kw): s_.live -= len(list(qs)); return s_.b.free(qs, *a, **kw)
        def info_tag(s_, t, *a, **kw): s_.stage = t.split(':')[-1]; s_._note(); return s_.b.info_tag(t, *a, **kw)
    bld = _PB(bld)
x = bld.create_quantum_register(22, 'x')

# ---------- N ----------
s = bld.alloc_qubits(4)
SH = [(16, 3), (8, 2), (4, 1), (2, 0)]


def zero_flag(a, tgt):
    top = x[22 - a:22]
    for q in top: bld.x(q)
    bld.multi_controlled_x(top, tgt)
    for q in top: bld.x(q)


def cshift(a, c, inverse=False):
    idx = list(range(21 - a, -1, -1))
    for i in (reversed(idx) if inverse else idx):
        bld.cswap(c, x[i], x[i + a])


bld.info_tag('@stage:norm')
for a, b in SH:
    zero_flag(a, s[b])
    if 'nshift' in OPT: cshift(a, s[b])
    else: bld.left_rotate(x, a, control=s[b])

# ---------- registers ----------
addr = x[22 - K:22]
REG = {}          # k -> dict(lo, vb, hi) or plain list


def num(k):       # numeric register of R_k (little endian)
    r = REG[k]
    return km.array(list(r['lo']) + list(r['hi'])) if isinstance(r, dict) else r


def tgt_and_table():
    qs, offs, words = [], 0, [0] * (1 << K)
    parts = []
    for k in range(P, -1, -1):
        if k == P:
            q = list(REG[k]); val = C[k]
        else:
            r = REG[k]; b, L, H = SPL[k]
            q = list(r['lo']) + [r['vb']] + list(r['hi']); val = L | (H << (b + 1))
            if k == 0 and SP0:
                val = (L & ((1 << SP0) - 1)) | (MIDV << SP0) | (H << (b + 1)) | (B0 << len(q))
                q = q + list(r['cnt'])
        parts.append((offs, val)); qs += q; offs += len(q)
    for adr in cells:
        w = 0
        for o, val in parts: w |= int(val[adr]) << o
        words[adr] = w
    return km.array(qs), words


def load():
    REG[P] = bld.alloc_qubits(WID[P])
    for k in range(P - 1, -1, -1):
        b = SPL[k][0]
        lo = bld.alloc_qubits(b); vb = bld.alloc_qubits(1)[0]; hi = bld.alloc_qubits(WID[k] - b - (len(TRIM) if k == 0 else 0))
        REG[k] = dict(lo=lo, vb=vb, hi=hi)
        if k == 0 and SP0: REG[k]['cnt'] = bld.alloc_qubits(W0)
    tg, table = tgt_and_table()
    with bld.unary_iteration(addr, range(1 << (K - 2), 1 << K)) as it:
        for v, mq in it:
            for j in range(len(tg)):
                if (table[v] >> j) & 1:
                    bld.cx(mq, tg[j])


def unload():
    tg, table = tgt_and_table()
    bld.del_lookup(table=table, address=addr, target=tg)
    bld.free(tg)


NROWS = 0


def own_add(off, tgt):
    """tgt += off (mod 2^len(tgt)), off may be shorter (zero-extended implicitly).  Own ripple adder with AND carries
    (init_and) uncomputed by measurement (del_and): len(tgt)-1 Toffoli; the zero-extended part is an AND chain."""
    n, m = len(tgt), len(off)
    if n == 0: return
    cs = bld.alloc_qubits(n - 1) if n > 1 else []
    c = lambda i: cs[i - 1]                      # carry into bit i (i >= 1)
    for i in range(n - 1):
        if i < m:
            if i: bld.cx(c(i), off[i]); bld.cx(c(i), tgt[i])
            bld.init_and(off[i], tgt[i], c(i + 1))
            if i: bld.cx(c(i), c(i + 1))
        else:
            bld.init_and(tgt[i], c(i), c(i + 1))
    j = n - 1
    if j < m: bld.cx(off[j], tgt[j])
    if j: bld.cx(c(j), tgt[j])
    for i in range(n - 2, -1, -1):
        if i < m:
            if i: bld.cx(c(i), c(i + 1))
            bld.del_and(off[i], tgt[i], c(i + 1))
            if i: bld.cx(c(i), off[i])
            bld.cx(off[i], tgt[i])
        else:
            bld.del_and(tgt[i], c(i), c(i + 1))
            bld.cx(c(i), tgt[i])
    if cs: bld.free(cs)


def own_sub(off, tgt):
    for q in tgt: bld.x(q)
    own_add(off, tgt)
    for q in tgt: bld.x(q)


ADD = (own_add, own_sub) if 'gadd' in OPT else (lambda o, target: bld.iadd(o, target=target),
                                                 lambda o, target: bld.isub(o, target=target))


def level(k, inverse=False):
    global NROWS
    r = REG[k]; b = SPL[k][0]
    lowx = km.array(list(r['lo']) + [r['vb']])
    src = num(k + 1)
    ops = []
    for i, sh in PM.rows(K, P, F, k):
        if sh >= len(src): continue
        if sh >= 0: off, tgt = src[sh:], lowx
        else: off, tgt = src, lowx[-sh:]
        if len(tgt) == 0: continue
        off = off[:len(tgt)]
        if PAD is not None and len(off) < len(tgt):        # zero-pad the offset with the clean shift-extension qubits
            off = km.array(list(off) + list(PAD[:len(tgt) - len(off)]))
        ops.append((off, tgt, x[i]))
    NROWS += len(ops)
    if 'rows' in OPT and not inverse:
        print(f'level {k}: b={b} rows (i,len off,len tgt):', [(len(o), len(t_)) for o, t_, _ in ops])
    def carry(fn):                                       # hi +-= vb
        if 'gadd' in OPT:
            (own_add if fn == bld.iadd else own_sub)(km.array([r['vb']]), r['hi'])
        elif PAD is not None:
            fn(km.array([r['vb']] + list(PAD[:len(r['hi']) - 1])), target=r['hi'])
        else:
            fn(1, target=r['hi'], control=r['vb'])
    if inverse:
        carry(bld.isub)
    if k == 0 and SP0:
        ops2 = []
        lo_t = km.array(list(lowx[:SP0]) + list(r['cnt'])); mid = lowx[SP0:]
        for off, tgt, c in ops:
            assert len(tgt) == len(lowx)
            ops2.append((off[:SP0], lo_t, c))
        for off, tgt, c in ops:
            if len(off) > SP0: ops2.append((off[SP0:], mid, c))
        ops = ops2 + [(r['cnt'], mid, None)]
    for off, tgt, c in (reversed(ops) if inverse else ops):
        if c is None:
            (own_sub if inverse else own_add)(off, tgt); continue
        for q in tgt: bld.cx(c, q)
        (ADD[1] if inverse else ADD[0])(off, tgt) if 'gadd' in OPT else \
            (bld.isub if inverse else bld.iadd)(off, target=tgt)
        for q in tgt: bld.cx(c, q)
    if not inverse:
        carry(bld.iadd)


bld.info_tag('@stage:load')
load()
NPAD = max([int(o[4:]) for o in OPT if o.startswith('pad=')] + [10 if 'pad' in OPT else 0])
PAD = bld.alloc_qubits(max(NPAD, 10)) if NPAD else None
HALF2 = [int(o[6:]) for o in OPT if o.startswith('half2=')] + ([1 << (K - 1)] if 'half2' in OPT else [])
H2END = HALF2[0] if HALF2 else None


def half2(inverse=False):
    # half2[=E]: while R_P is idle (level 0 .. unlevel 0) hold it in one qubit fewer.  Tables keep C_P even in the cells
    # 2^(K-2) <= a < E (E = 2^(K-2) + 2^j) and C_P < 2^(WID_P-1) in the others, so a rotation by one controlled on
    # "a < E" (WID_P-1 CSWAPs; the predicate is an AND of negated address bits, one init_and per extra bit) leaves the
    # top qubit 0 in every cell.
    r = list(REG[P])
    j = (H2END - (1 << (K - 2))).bit_length() - 1
    bits = [addr[K - 1]] + [addr[i] for i in range(j, K - 2)]
    if inverse:
        r.append(bld.alloc_qubits(1)[0]); REG[P] = km.array(r)
    for q in bits: bld.x(q)
    ch = bld.alloc_qubits(len(bits) - 1) if len(bits) > 1 else []
    prev = bits[0]
    for t in range(len(bits) - 1):
        bld.init_and(prev, bits[t + 1], ch[t]); prev = ch[t]
    idx = list(range(len(r) - 1))
    for i in (reversed(idx) if inverse else idx):
        bld.cswap(prev, r[i], r[i + 1])
    for t in range(len(bits) - 2, -1, -1):
        bld.del_and(ch[t - 1] if t else bits[0], bits[t + 1], ch[t])
    if ch: bld.free(ch)
    for q in bits: bld.x(q)
    if not inverse:
        bld.free([r[-1]]); REG[P] = km.array(r[:-1])


def cubes_of(S):
    """cells set S (subset of 2^(K-2)..2^K-1) as aligned blocks -> cubes {bit: value} on the address bits; cells below
    2^(K-2) never occur, so bit K-2 is dropped from a cube that fixes bit K-1 = 0."""
    S = set(int(v) for v in S); out = []
    while S:
        c = min(S); sz = 1
        while c % (2 * sz) == 0 and all(v in S or v < (1 << (K - 2)) for v in range(c, c + 2 * sz)) and c + 2 * sz <= (1 << K):
            sz *= 2
        blk = [v for v in range(c, c + sz) if v >= (1 << (K - 2))]
        if not blk: break
        for v in blk: S.discard(v)
        j = sz.bit_length() - 1
        cube = {i: (c >> i) & 1 for i in range(j, K)}
        if cube.get(K - 1) == 0: cube.pop(K - 2, None)
        out.append(cube)
    return out


def clr_top(cubes, tgt):
    """tgt ^= OR of disjoint cubes on the address bits: a trie of init_and nodes (shared prefixes), CX at leaves."""
    import itertools
    bits = sorted({i for c in cubes for i in c}, reverse=True)
    def nodes(order):
        pre = set()
        for c in cubes:
            lit = [(i, c[i]) for i in order if i in c]
            for t in range(2, len(lit) + 1): pre.add(tuple(lit[:t]))
        return len(pre)
    best = min(itertools.permutations(bits), key=nodes) if len(bits) <= 7 else tuple(bits)
    lits = [[(i, c[i]) for i in best if i in c] for c in cubes]
    made = {}                                  # prefix -> qubit holding the AND
    order = []
    def lit_flip(pref, first):                 # X the raw address literals that must be 0 (per use, polarity local)
        fl = [pref[-1]] + ([pref[0]] if first else [])
        for i, v in fl:
            if v == 0: bld.x(addr[i])
    def get(pref):
        if len(pref) == 1:
            return None
        if pref in made: return made[pref]
        a_ = get(pref[:-1]); q = bld.alloc_qubits(1)[0]
        x0 = addr[pref[0][0]] if a_ is None else a_
        lit_flip(pref, a_ is None); bld.init_and(x0, addr[pref[-1][0]], q); lit_flip(pref, a_ is None)
        made[pref] = q; order.append((pref, x0, a_ is None))
        return q
    for l in lits:
        q = get(tuple(l))
        if q is not None: bld.cx(q, tgt)
        else:
            lit_flip(tuple(l), False); bld.cx(addr[l[0][0]], tgt); lit_flip(tuple(l), False)
    for pref, x0, first in reversed(order):
        lit_flip(pref, first); bld.del_and(x0, addr[pref[-1][0]], made[pref]); lit_flip(pref, first)
        bld.free([made[pref]])
    return len(order)


CLR = None
if 'clr' in OPT:                               # after half2, clear R_P's idle top bit by XOR with an address predicate
    cP = C[P][cells]; v = np.where(cells < H2END, cP // 2, cP); top = WID[P] - 2
    assert (v < (1 << (top + 1))).all()
    CLR = cubes_of(cells[((v >> top) & 1) == 1]); print('clr cubes:', CLR)


def clr(inverse=False):
    r = list(REG[P])
    if inverse:
        r.append(bld.alloc_qubits(1)[0]); REG[P] = km.array(r)
    n = clr_top(CLR, r[-1])
    if not inverse:
        print('clr: init_and per direction', n)
        bld.free([r[-1]]); REG[P] = km.array(r[:-1])


if H2END:
    assert H2END - (1 << (K - 2)) in [1 << j for j in range(K - 2)], 'half2=E needs E = 2^(K-2) + 2^j'
    cP = C[P][cells]; inr = cells < H2END
    assert (cP[inr] % 2 == 0).all() and (cP[~inr] < (1 << (WID[P] - 1))).all(), 'half2: tables not prepared'
for k in range(P - 1, -1, -1):
    bld.info_tag(f'@stage:level{k}'); level(k)
    if k == 1 and H2END: half2()
    if k == 1 and CLR: clr()

bld.info_tag('@stage:shift')
ext = PAD[:10] if PAD is not None else bld.alloc_qubits(10)
CQ = bld.alloc_qubits(len(TRIM)) if TRIM else []
for q, v in zip(CQ, TRIM):
    if v: bld.x(q)
Y = km.array(list(num(0)[:F[0] + 1]) + list(CQ) + list(ext))
assert len(Y) == F[0] + 11
W = len(Y)
bld.left_rotate(Y, s)
bld.info_tag('@stage:phase')
drop = F[0] + 10 - LOWCUT
for q in range(max(drop, 0), W):
    kk = F[0] + 10 - q
    if kk >= 1:
        bld.z_pow(Y[q], 2.0**(1 - kk) if kk <= 60 else 0)
bld.info_tag('@stage:unshift')
bld.right_rotate(Y, s)
if PAD is None: bld.free(ext)
for q, v in zip(CQ, TRIM):
    if v: bld.x(q)
if TRIM: bld.free(CQ)
for k in range(P):
    if k == 1 and CLR: clr(inverse=True)
    if k == 1 and H2END: half2(inverse=True)
    bld.info_tag(f'@stage:unlevel{k}'); level(k, inverse=True)
if PAD is not None: bld.free(PAD)
bld.info_tag('@stage:unload')
unload()
bld.info_tag('@stage:unnorm')
for a, b in reversed(SH):
    if 'nshift' in OPT: cshift(a, s[b], inverse=True)
    else: bld.right_rotate(x, a, control=s[b])
    if 'mflag' in OPT:                       # clear the flag by X measurement; phase fix-up only when the outcome is 1
        mb = bld.alloc_bits(1)
        bld.hmr(s[b], mb[0])
        bld.push_condition(mb[0])
        top = x[22 - a:22]
        for q in top: bld.x(q)
        if a == 2:
            bld.cz(top[0], top[1])
        else:
            ch = bld.alloc_qubits(a - 2)       # AND chain of the first a-1 bits, CZ with the last, chain removed by measurement
            prev = top[0]
            for j in range(a - 2):
                bld.init_and(prev, top[j + 1], ch[j]); prev = ch[j]
            bld.cz(prev, top[-1])
            for j in range(a - 3, -1, -1):
                bld.del_and(ch[j - 1] if j else top[0], top[j + 1], ch[j])
            bld.free(ch)
        for q in top: bld.x(q)
        bld.pop_condition()
        bld.free(mb)
    else:
        zero_flag(a, s[b])
bld.free(s)

circ = bld.finish_circuit()
st = circ.operation_statistics()
print(f'v2 K={K} p={P} F={F[::-1]} widths={[WID[k] for k in range(P, -1, -1)]} split={[SPL[k][0] for k in range(P-1,-1,-1)]}'
      f' lowcut={LOWCUT} opts={sorted(OPT)}: Q={circ.num_qubits} Toffoli={st.num_toffoli_like} T={st.num_t_like}'
      f' rot={st.num_z_pow(min_clifford_hierarchy_level=4)} rows={NROWS}')
if 'peak' in OPT: print('peak live qubits per stage:', bld.pk)
if 'acct' in OPT:
    import collections
    cnt = collections.Counter(); cur = 'norm'
    for line in str(circ).splitlines():
        t = line.split()
        if not t: continue
        if t[0] == 'INFO_TAG' and '@stage:' in line: cur = line.split('@stage:')[1].strip().strip('"')
        elif t[0] in ('CCX', 'CCZ', 'CSWAP'): cnt[cur] += 1
    print(dict(cnt))
circ.to_file(OUT, format='kmb')
