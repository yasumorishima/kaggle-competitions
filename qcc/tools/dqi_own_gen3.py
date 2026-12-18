"""(own, Q-C F2) DQI MBUC decoder with a Berlekamp-Massey key-equation solver (100% our code; kickmix primitives
as parts). Classical op-level model: scratchpad f2/bmmodel2.py (0 mismatches at b4/b6/b8/b12).

Parts (separate functions so other forms can reuse them):
  * bm_step(r)      one BM iteration on (C, Bh, delta) with C_0 = 1 implicit (a constant register for the root loop):
        d = S_r + sum_i C_i S_{r-i};  ch = (delta >= 0) and d != 0   (change bit, kept: n qubits)
        C ^= d*Bh;  Bh ^= [ch] d^{-1} * C;  Bh <- x*Bh (cyclic buffer of l+1 registers: a coefficient that wraps is
        only ever multiplied by d = 0, see the model);  delta <- ch ? ~delta : delta+1  (delta = r - 2L, two's compl.)
        d is cleared: if delta < 0 it is pushed on the record stack (rec_push); if ch, d = 1/Bh[1].
  * rec_push(r, c)  controlled push of d on a stack of l registers (prefix rotation + cswap): at most l pushes.
  * omega_inplace() Omega_k = sum_{i<=k} C_i S_{k-i} written over S_k (k = l-1 .. 0): no new registers.
  * root loop       as v2 (Forney e = Omega(x) x / (x Lambda'(x)), per-root inverse), then everything is undone.
usage: python3.13 -I dqi_own_gen3.py <host dir> <b> <n> <m> <out.kmb> [kmul] [scaf]"""
import sys, os
import numpy as np
H0, B, N, M, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
OPT = set(sys.argv[6:])
sys.path[:0] = [os.path.join(H0, 'kickmix'), os.path.dirname(os.path.abspath(__file__))]
import kickmix as km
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
def inv_init(x):
    if 'scaf' in OPT:
        t, sc = bld.init_gf2_inverse_with_scaffold(x, field=F); return (t, sc)
    return (bld.init_gf2_inverse(x, field=F), None)
def inv_del(x, ts):
    t, sc = ts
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
chb = bld.alloc_qubits(N)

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
    ch = chb[r]; box = {}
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
        ivs = inv_init(d); di = ivs[0]; dc = qreg()
        for k in range(B): bld.ccx(ch, di[k], dc[k])
        seq = [('c0', 0)] + [('m', i) for i in range(1, nC + 1)]
        for kind, i in (reversed(seq) if inv else seq):
            if kind == 'c0': bld.gf2_iadd(dc, target=Bh[0])
            else: ixmul(dc, C[i], Bh[i])
        for k in range(B): bld.ccx(ch, di[k], dc[k])
        bld.free(dc); inv_del(d, ivs)
    def d_clear():
        d = box['d']; b1 = st['Bh'][1]
        ivs = inv_init(b1); iv = ivs[0]
        for k in range(B): bld.ccx(ch, iv[k], d[k])
        inv_del(b1, ivs)
    def delta(inv):
        if not inv:
            for k in range(WD): bld.cx(ch, dl[k])
            bld.x(ch); bld.iadd(1, target=dl, control=ch); bld.x(ch)
        else:
            bld.x(ch); bld.isub(1, target=dl, control=ch); bld.x(ch)
            for k in range(WD): bld.cx(ch, dl[k])
    if not inverse:
        box['d'] = qreg(); disc(); chbit(); c_update(); b_update(False)
        st['Bh'] = relabel(st['Bh'], up=True)
        rec_push(r, sgn, box['d'], False); d_clear(); bld.free(box['d'])
        delta(False)
    else:
        delta(True)
        box['d'] = qreg(); d_clear(); rec_push(r, sgn, box['d'], True)
        st['Bh'] = relabel(st['Bh'], up=False)
        b_update(True); c_update(); chbit(); disc(); bld.free(box['d'])

def omega_inplace(inverse):
    seq = [(k, i) for k in reversed(range(L)) for i in range(1, k + 1)]
    for k, i in (reversed(seq) if inverse else seq): ixmul(C[i], S[k - i], S[k])

for r in range(N): bm_step(r, False)
omega_inplace(False)
setconst(C0, 1)
sig = C; om = S[:L]

# ---------- root loop (as v2: per-root inverse) ----------
mp = bld.alloc_bits(B); cur = 0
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
    invs = inv_init(Ov); invO = invs[0]; P = prod_init(Wv, invO)
    bld.gf2_imul(apow(-j), target=P, field=F)
    pb = bld.alloc_qubits(1)[0]; z = bld.alloc_qubits(1)[0]
    def parity():
        for k in range(B):
            bld.push_condition(mp[k]); bld.cx(P[k], pb); bld.pop_condition()
    parity(); bld.flip_if_equal(Ev, 0, target=z); bld.cz(z, pb); bld.flip_if_equal(Ev, 0, target=z); parity()
    bld.free(km.array([pb, z]))
    bld.gf2_idiv(apow(-j), target=P, field=F)
    prod_del(Wv, invO, P)
    inv_del(Ov, invs)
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
print(f'b={B} n={N} m={M} opts={sorted(OPT)}: qubits {circ.num_qubits}, static Toffoli-like {s.num_toffoli_like}, ops {len(circ)}')
