"""(own, Q-C v5) DQI MBUC decoder = v4 (dqi_own_gen4.py: F2 BM, own inversion chain, Toffoli-free root phase) with two
qubit cuts in the BM (100% our code; kickmix primitives as parts).
  * no stored change bits: the change bit of step r is recomputed from the state after the step as
        ch = [delta_(r+1) < 0] and [Bh[1] != 0]
    (Bh is a cyclic buffer, so Bh[1] may hold a wrapped coefficient, but only when delta >= 0).  Classical check:
    dqi_own_chb_model.py, 0 mismatches at b4/b6/b8/b12.  -n qubits (n = 70 at full size), +~25 Toffoli per step and
    direction.
  * the inverse from the chain is used as a view (parity forms into one temporary qubit), not copied out: -B qubits.
Design note (dqi_own_f2free_model.py): freeing the used syndromes during the BM does not lower the peak in this form
(peak 177 -> 159 coefficient registers at best, needs Omega-free values and a data-dependent shift; deg C < L at ~1% of
full-size shots), so it is not in v5.
usage: python3.13 -I dqi_own_gen5.py <host dir> <b> <n> <m> <out.kmb>"""
import sys, os
import numpy as np
H0, B, N, M, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
OPT = {'kmul', 'own_inv'} | set(sys.argv[6:])
sys.path[:0] = [os.path.join(H0, 'kickmix'), os.path.dirname(os.path.abspath(__file__))]
import kickmix as km
import dqi_own_chain as CH
F = km.GF2Field(B); Q1 = (1 << B) - 1; L = N // 2
alpha = F.primitive_element
def apow(k): return F.pow(alpha, k % Q1)
TOP = N; HV = L + 2; LUV = L + 5

# ---------- classical gauge ----------
def mulmat(c):
    return np.array([[(F.mul(c, 1 << k) >> r) & 1 for k in range(B)] for r in range(B)], np.uint8)
def gf2_solve(A, R):
    A = A.copy() % 2; R = R.copy() % 2; k = A.shape[0]; row = 0
    for col in range(k):
        p = next((r for r in range(row, k) if A[r, col]), None); assert p is not None
        A[[row, p]] = A[[p, row]]; R[[row, p]] = R[[p, row]]
        for r in range(k):
            if r != row and A[r, col]: A[r] ^= A[row]; R[r] ^= R[row]
        row += 1
    return R
J0 = list(range(N)); ROOTS = [j for j in range(M) if j not in J0]
Gt = {j: np.vstack([mulmat(apow((i + 1) * j)) for i in range(N)]) for j in range(M)}
Kmat = gf2_solve(np.hstack([Gt[j] for j in J0]).T.copy(), np.eye(N * B, dtype=np.uint8))

# ---------- own Karatsuba ----------
def kara(n):
    if n == 1: return [(1, 1, 1)]
    if n == 2: return [(1, 1, 0b011), (2, 2, 0b110), (3, 3, 0b010)]
    if n == 3:
        return [(1, 1, 0b00111), (2, 2, 0b01110), (4, 4, 0b11100), (3, 3, 0b00010), (5, 5, 0b00100), (6, 6, 0b01000)]
    h = (n + 1) // 2; lo = (1 << h) - 1; out = []
    for a, b, p in kara(h): out.append((a, b, p ^ (p << h)))
    for a, b, p in kara(n - h): out.append((a << h, b << h, (p << h) ^ (p << 2 * h)))
    def fold(m): return ((m & lo) | ((m & lo) << h)) & ((1 << n) - 1)
    for a, b, p in kara(h): out.append((fold(a), fold(b), p << h))
    return out
KARA = []
for a, b, p in kara(B):
    o = 0
    for k in range(2 * B):
        if (p >> k) & 1: o ^= (F.pow(2, k) if k else 1)
    if o: KARA.append((a, b, o))

if os.environ.get('DQI_COUNT'):
    from dqi_own_count import CountingBuilder; bld = CountingBuilder()
else:
    bld = km.CircuitBuilder()
S = [bld.create_quantum_register(B, f'S{i}') for i in range(N)]
E = [bld.create_classical_register(B, f'E{j}') for j in range(M)]
def qreg(): return bld.alloc_qubits(B)
def setconst(reg, v):
    for k in range(len(reg)):
        if (v >> k) & 1: bld.x(reg[k])

def own_ixor_mul(x, y, t):
    ta, tb, tp = bld.alloc_qubits(3)
    for am, bm, om in KARA:
        def form(m, reg, tmp):
            bits = [k for k in range(B) if (m >> k) & 1]
            if len(bits) == 1: return reg[bits[0]], []
            for k in bits: bld.cx(reg[k], tmp)
            return tmp, bits
        qa, ba = form(am, x, ta); qb, bb = form(bm, y, tb)
        outs = [k for k in range(B) if (om >> k) & 1]
        if len(outs) == 1: bld.ccx(qa, qb, t[outs[0]])
        else:
            bld.ccx(qa, qb, tp)
            for k in outs: bld.cx(tp, t[k])
            bld.del_and(qa, qb, tp)
        for k in bb: bld.cx(y[k], tb)
        for k in ba: bld.cx(x[k], ta)
    bld.free(km.array([ta, tb, tp]))
def ixmul(x, y, t):
    if 'kmul' in OPT: own_ixor_mul(x, y, t)
    else: bld.ixor_gf2_mul(x, y, target=t, field=F)
def own_del_mul(x, y, t):
    """clear t = x*y (our Karatsuba form) by X-basis measurement; phase fix-up per product: CZ(form_a, form_b)
    conditioned on the parity of the outcomes over that product's output mask (0 Toffoli)."""
    meas = bld.alloc_bits(B); cb = bld.alloc_bits(1)[0]; ta, tb = bld.alloc_qubits(2)
    bld.hmr(t, meas)
    for am, bm, om in KARA:
        def form(m, reg, tmp):
            bits = [k for k in range(B) if (m >> k) & 1]
            if len(bits) == 1: return reg[bits[0]], []
            for k in bits: bld.cx(reg[k], tmp)
            return tmp, bits
        qa, ba = form(am, x, ta); qb, bb = form(bm, y, tb)
        bld.bit_store(cb, False)
        for k in range(B):
            if (om >> k) & 1: bld.cx(meas[k], cb)
        bld.push_condition(cb); bld.cz(qa, qb); bld.pop_condition()
        for k in bb: bld.cx(y[k], tb)
        for k in ba: bld.cx(x[k], ta)
    bld.bit_store(meas, False); bld.bit_store(cb, False)
    bld.free(km.array([ta, tb])); bld.free(meas); bld.free(cb)
# ---------- views and the own inversion chain ----------
SQ = CH.sq_matrix(B, F.mul); SQP = {j: CH.mat_pow(SQ, j) for j in range(B)}; ID = CH.ident(B)
KT = CH.kara_terms(B, F.pow); PLAN = CH.chain_plan(B); _FC = {}
def vforms(jx, jy):
    if (jx, jy) not in _FC:
        _FC[(jx, jy)] = [(CH.form_mask(a, SQP[jx]), CH.form_mask(b, SQP[jy]), o) for a, b, o in KT]
    return _FC[(jx, jy)]
def vform(m, reg, tmp):
    bits = [k for k in range(B) if (m >> k) & 1]
    if len(bits) == 1: return reg[bits[0]], []
    for k in bits: bld.cx(reg[k], tmp)
    return tmp, bits
def same(a, b): return repr(a) == repr(b)
def own_mulv(x, jx, y, jy, t):
    """t ^= x^(2^jx) * y^(2^jy)"""
    ta, tb, tp = bld.alloc_qubits(3)
    for fa, fb, o in vforms(jx, jy):
        qa, ba = vform(fa, x, ta); qb, bb = vform(fb, y, tb)
        outs = [k for k in range(B) if (o >> k) & 1]
        if same(qa, qb):                          # x and y are views of one register: q AND q = q
            for k in outs: bld.cx(qa, t[k])
        elif len(outs) == 1: bld.ccx(qa, qb, t[outs[0]])
        else:
            bld.ccx(qa, qb, tp)
            for k in outs: bld.cx(tp, t[k])
            bld.del_and(qa, qb, tp)
        for k in bb: bld.cx(y[k], tb)
        for k in ba: bld.cx(x[k], ta)
    bld.free(km.array([ta, tb, tp]))
def own_condphase(x, jx, y, jy, bits_of, cbits):
    """phase (-1)^(sum_p form_a*form_b*parity(cbits & bits_of(o_p))), one conditioned CZ per term (0 Toffoli)"""
    cb = bld.alloc_bits(1)[0]; ta, tb = bld.alloc_qubits(2)
    for fa, fb, o in vforms(jx, jy):
        sel = bits_of(o)
        if not sel: continue
        qa, ba = vform(fa, x, ta); qb, bb = vform(fb, y, tb)
        bld.bit_store(cb, False)
        for k in sel: bld.cx(cbits[k], cb)
        bld.push_condition(cb)
        if same(qa, qb): bld.z(qa)
        else: bld.cz(qa, qb)
        bld.pop_condition()
        for k in bb: bld.cx(y[k], tb)
        for k in ba: bld.cx(x[k], ta)
    bld.bit_store(cb, False); bld.free(km.array([ta, tb])); bld.free(cb)
def own_del_mulv(x, jx, y, jy, t):
    """clear t = x^(2^jx) * y^(2^jy) by X measurement and CZ fix-ups"""
    meas = bld.alloc_bits(B); bld.hmr(t, meas)
    own_condphase(x, jx, y, jy, lambda o: [k for k in range(B) if (o >> k) & 1], meas)
    bld.bit_store(meas, False); bld.free(meas)
def own_inv_init(v):
    regs = {1: v}; made = []
    for new, i, j, k in PLAN:
        t = qreg(); own_mulv(regs[i], j, regs[k], 0, t); regs[new] = t; made.append((t, regs[i], j, regs[k]))
    return regs[B - 1], made                     # v^-1 = view (regs[B-1], 1)
def own_inv_del(made):
    for t, xi, j, xk in reversed(made): own_del_mulv(xi, j, xk, 0, t); bld.free(t)
def materialize(reg, j):
    t = qreg()
    for r in range(B):
        for c in range(B):
            if SQP[j][r][c]: bld.cx(reg[c], t[r])
    return t
def unmaterialize(reg, j, t):
    for r in range(B):
        for c in range(B):
            if SQP[j][r][c]: bld.cx(reg[c], t[r])
    bld.free(t)
def ccx_view(ctl, reg, j, target):
    """target[k] ^= ctl AND (reg^(2^j))[k], through one temporary parity qubit"""
    tq = bld.alloc_qubits(1)[0]
    for k in range(B):
        cols = [c for c in range(B) if SQP[j][k][c]]
        if len(cols) == 1: bld.ccx(ctl, reg[cols[0]], target[k]); continue
        for c in cols: bld.cx(reg[c], tq)
        bld.ccx(ctl, tq, target[k])
        for c in cols: bld.cx(reg[c], tq)
    bld.free(km.array([tq]))
def inv_init(x):
    if 'own_inv' in OPT:
        last, made = own_inv_init(x); return (last, made)
    if 'scaf' in OPT:
        t, sc = bld.init_gf2_inverse_with_scaffold(x, field=F); return (t, sc)
    return (bld.init_gf2_inverse(x, field=F), None)
def inv_del(x, ts):
    t, sc = ts
    if 'own_inv' in OPT:
        own_inv_del(sc); return
    if sc is not None:
        bld.del_gf2_inverse_with_scaffold(x, target=t, scaffold=sc, field=F); bld.free(sc)
    else: bld.del_gf2_inverse(x, target=t, field=F)
    bld.free(t)
def prod_init(x, y):
    if 'kmul' in OPT:
        t = qreg(); own_ixor_mul(x, y, t); return t
    return bld.init_gf2_mul(x, y, field=F)
def prod_del(x, y, t):
    if 'kmul' in OPT: own_del_mul(x, y, t)
    else: bld.del_gf2_mul(x, y, target=t, field=F)
    bld.free(t)

def rot(ctrl, arr, up, inv=False):
    """controlled cyclic rotation of a list of registers by one (up: new[i]=old[i-1])"""
    pairs = [(i, i - 1) for i in range(len(arr) - 1, 0, -1)]
    if not up: pairs = pairs[::-1]
    if inv: pairs = pairs[::-1]
    for a, b in pairs: bld.cswap(ctrl, arr[a], arr[b])
def relabel(arr, up):
    return [arr[-1]] + arr[:-1] if up else arr[1:] + [arr[0]]

# ---------- gauge (as v2) ----------
g = bld.alloc_bits(N * B)
mJ0 = [E[j][k] for j in J0 for k in range(B)]
for r in range(N * B):
    for c in np.flatnonzero(Kmat[r]): bld.cx(mJ0[int(c)], g[r])
for i in range(N):
    for r in range(B):
        bld.push_condition(g[i * B + r]); bld.z(S[i][r]); bld.pop_condition()

# ---------- BM state ----------
LB = L + 1
WD = (N + 2).bit_length() + 1
C0 = qreg(); C = [C0] + [qreg() for _ in range(L)]
st = {'Bh': [qreg() for _ in range(LB)], 'rec': [qreg() for _ in range(L)]}
setconst(st['Bh'][1], 1)
dl = bld.alloc_qubits(WD); sgn = dl[WD - 1]

def rec_push(r, ctl, d, inverse):
    """controlled push: rotate rec[0..p-1] up by one (rec[p-1] is 0), then swap d into rec[0]."""
    p = min(r + 1, L); rec = st['rec'][:p]
    if not inverse:
        if p > 1: rot(ctl, rec, up=True)
        for k in range(B): bld.cswap(ctl, d[k], rec[0][k])
    else:
        for k in range(B): bld.cswap(ctl, d[k], rec[0][k])
        if p > 1: rot(ctl, rec, up=True, inv=True)

def bm_step(r, inverse):
    ch = bld.alloc_qubits(1)[0]; box = {}
    nC = min(r + 1, L)                    # Bh (true degree <= r+1) and C (degree <= r) are 0 above this index
    def disc():
        d = box['d']
        for k in range(B): bld.cx(S[r][k], d[k])
        for i in range(1, min(r, L) + 1): ixmul(C[i], S[r - i], d)
    def chbit():
        d = box['d']; z = bld.alloc_qubits(1)[0]
        bld.flip_if_equal(d, 0, target=z)
        bld.x(sgn); bld.x(z); bld.ccx(sgn, z, ch); bld.x(z); bld.x(sgn)
        bld.flip_if_equal(d, 0, target=z); bld.free(z)
    def c_update():
        Bh = st['Bh']
        for i in range(1, nC + 1): ixmul(box['d'], Bh[i], C[i])
    def b_update(inv):
        d = box['d']; Bh = st['Bh']
        ivs = inv_init(d); dc = qreg()
        ccx_view(ch, ivs[0], 1, dc)
        seq = [('c0', 0)] + [('m', i) for i in range(1, nC + 1)]
        for kind, i in (reversed(seq) if inv else seq):
            if kind == 'c0': bld.gf2_iadd(dc, target=Bh[0])
            else: ixmul(dc, C[i], Bh[i])
        ccx_view(ch, ivs[0], 1, dc)
        bld.free(dc); inv_del(d, ivs)
    def d_clear():
        d = box['d']; b1 = st['Bh'][1]
        ivs = inv_init(b1)
        ccx_view(ch, ivs[0], 1, d)
        inv_del(b1, ivs)
    def delta(inv):
        if not inv:
            for k in range(WD): bld.cx(ch, dl[k])
            bld.x(ch); bld.iadd(1, target=dl, control=ch); bld.x(ch)
        else:
            bld.x(ch); bld.isub(1, target=dl, control=ch); bld.x(ch)
            for k in range(WD): bld.cx(ch, dl[k])
    def ch_from_state():                  # ch ^= [delta_(r+1) < 0] and [Bh[1] != 0]
        z = bld.alloc_qubits(1)[0]; b1 = st['Bh'][1]
        bld.flip_if_equal(b1, 0, target=z); bld.x(z); bld.ccx(sgn, z, ch); bld.x(z)
        bld.flip_if_equal(b1, 0, target=z); bld.free(km.array([z]))
    if not inverse:
        box['d'] = qreg(); disc(); chbit(); c_update(); b_update(False)
        st['Bh'] = relabel(st['Bh'], up=True)
        rec_push(r, sgn, box['d'], False); d_clear(); bld.free(box['d'])
        delta(False); ch_from_state(); bld.free(km.array([ch]))
    else:
        ch_from_state(); delta(True)
        box['d'] = qreg(); d_clear(); rec_push(r, sgn, box['d'], True)
        st['Bh'] = relabel(st['Bh'], up=False)
        b_update(True); c_update(); chbit(); disc(); bld.free(box['d']); bld.free(km.array([ch]))

def omega_inplace(inverse):
    seq = [(k, i) for k in reversed(range(L)) for i in range(1, k + 1)]
    for k, i in (reversed(seq) if inverse else seq): ixmul(C[i], S[k - i], S[k])

for r in range(N): bm_step(r, False)
omega_inplace(False)
setconst(C0, 1)
sig = C; om = S[:L]

# ---------- root loop (v4: chain inverse, AND-tree root test, Toffoli-free phase kickback) ----------
mp = bld.alloc_bits(B); cur = 0
def and_tree(v):
    for k in range(B): bld.x(v[k])
    nodes = list(v); made = []
    while len(nodes) > 1:
        nxt = []
        for i in range(0, len(nodes) - 1, 2):
            t = bld.alloc_qubits(1)[0]; bld.init_and(nodes[i], nodes[i + 1], t); made.append((nodes[i], nodes[i + 1], t))
            nxt.append(t)
        if len(nodes) % 2: nxt.append(nodes[-1])
        nodes = nxt
    return nodes[0], made
def and_tree_del(v, made):
    for a_, b_, t in reversed(made): bld.del_and(a_, b_, t); bld.free(km.array([t]))
    for k in range(B): bld.x(v[k])
for j in ROOTS:
    for k in range(1, L + 1): bld.gf2_imul(apow(-k * (j - cur)), target=sig[k], field=F)
    for k in range(1, L): bld.gf2_imul(apow(-k * (j - cur)), target=om[k], field=F)
    cur = j
    for k in range(B):
        bld.cx(E[j][k], mp[k])
        for r in np.flatnonzero(Gt[j][:, k]): bld.cx(g[int(r)], mp[k])
    odd = [k for k in range(3, L + 1, 2)]; even = [k for k in range(2, L + 1, 2)]
    seq = [('o', k) for k in odd] + [('e', 1)] + [('e', k) for k in even] + [('w', k) for k in range(1, L)]
    def sums(inv=False):
        for kind, k in (reversed(seq) if inv else seq):
            if kind == 'o': bld.gf2_iadd(sig[k], target=sig[1])
            elif kind == 'e': bld.gf2_iadd(sig[k], target=sig[0])
            else: bld.gf2_iadd(om[k], target=om[0])
    sums()
    Ev, Ov, Wv = sig[0], sig[1], om[0]
    z, tree = and_tree(Ev)
    last, made = own_inv_init(Ov)
    Wm = bld.alloc_qubits(B)
    for k in range(B): bld.init_and(z, Wv[k], Wm[k])
    cj = apow(-j)
    own_condphase(Wm, 0, last, 1, lambda o, cj=cj: [k for k in range(B) if (F.mul(cj, o) >> k) & 1], mp)
    for k in range(B): bld.del_and(z, Wv[k], Wm[k])
    bld.free(Wm)
    own_inv_del(made)
    and_tree_del(Ev, tree)
    sums(inv=True); bld.bit_store(mp, False)
for k in range(1, L + 1): bld.gf2_imul(apow(k * cur), target=sig[k], field=F)
for k in range(1, L): bld.gf2_imul(apow(k * cur), target=om[k], field=F)

# ---------- undo ----------
setconst(C0, 1)
omega_inplace(True)
for r in reversed(range(N)): bm_step(r, True)
setconst(st['Bh'][1], 1)
circ = bld.finish_circuit(); circ.to_file(OUT, format='kmb')
s = circ.operation_statistics()
print(f'v5 b={B} n={N} m={M} opts={sorted(OPT)}: qubits {circ.num_qubits}, static Toffoli-like {s.num_toffoli_like}, ops {len(circ)}')
