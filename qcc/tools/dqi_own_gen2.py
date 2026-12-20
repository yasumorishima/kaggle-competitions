"""(own, Q-C v2) DQI MBUC decoder with a record-free quotient-level EEA (100% our code; kickmix primitives as parts).

EEA (classical op-level model: scratchpad qc2/qmodel2.py, 0 mismatches at b4/b6/b8/b12):
  * A = r_{i-1}, B = r_i head-aligned at index TOP=n (B lives on the syndrome registers, in place).
  * U = t_{i-1}, V = t_i in V's head frame: V's leading coefficient always at index H = l+2.
  * exactly l iterations; iteration `it` is a B-shift if B's head is 0 (history bit hb[it], the only record kept,
    l qubits), else a quotient step of degree k = 1 + k2, k2 = hb[it-1] and not hb[it]:
        d0, d1, (d2) = top-down quotient coefficients (one inverse of B's head);  A -= q B;  U -= q V
        the d's are then CLEARED from the new cofactor's top (one inverse of V's head):
            d0 = U[H+1]/v, d1 = (U[H] - d0 V[H-1])/v, d2 = (U[H-1] - d0 V[H-2] - d1 V[H-1])/v
        swap (A,U) <-> (B,V); re-align heads by fixed rotations (+ one controlled by k2).
  * after the loop sigma = V (head frame), omega = B; V is rotated to the natural frame by deg sigma (counter
    computed from the hb bits), the root loop runs, then everything is undone in reverse.
Options: kmul (own Karatsuba 54-T multiplier; own measurement-based product delete), scaf (inverses keep the
Itoh-Tsujii scaffold so the delete is Toffoli-free: 315 instead of 630 T at b12), pair (degree-1 two-coefficient Karatsuba for A -= (d0 x + d1) B:
3 products per 2 coefficients).
usage: python3.13 -I dqi_own_gen2.py <host dir> <b> <n> <m> <out.kmb> [kmul] [pair]"""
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

# ---------- gauge ----------
g = bld.alloc_bits(N * B)
mJ0 = [E[j][k] for j in J0 for k in range(B)]
for r in range(N * B):
    for c in np.flatnonzero(Kmat[r]): bld.cx(mJ0[int(c)], g[r])
for i in range(N):
    for r in range(B):
        bld.push_condition(g[i * B + r]); bld.z(S[i][r]); bld.pop_condition()

# ---------- EEA state ----------
st = {'A': [qreg() for _ in range(N + 1)], 'B': [qreg()] + S,
      'U': [qreg() for _ in range(LUV)], 'V': [qreg() for _ in range(LUV)]}
setconst(st['A'][TOP], 1); setconst(st['V'][HV], 1)
hb = bld.alloc_qubits(L)

def reduce_A(dregs, A, Bq):
    """A[b-j] ^= d_j * B[b]; with 'pair', (d0, d1) use 3 products per 2 coefficients of B."""
    d0, d1, d2 = dregs
    if 'pair' in OPT:
        s01 = qreg(); bld.gf2_iadd(d0, target=s01); bld.gf2_iadd(d1, target=s01)
        b = N
        while b >= 1:              # pair (B[b], B[b-1]): A[b]^=d0B[b], A[b-1]^=d0B[b-1]+d1B[b], A[b-2]^=d1B[b-1]
            hi, lo = Bq[b], Bq[b - 1]
            p1 = prod_init(d0, hi); bld.gf2_iadd(p1, target=A[b]); bld.gf2_iadd(p1, target=A[b - 1])
            p2 = prod_init(d1, lo)
            if b - 2 >= 0: bld.gf2_iadd(p2, target=A[b - 2])
            bld.gf2_iadd(p2, target=A[b - 1])
            bld.gf2_iadd(hi, target=lo)                 # lo <- lo + hi temporarily
            ixmul(s01, lo, A[b - 1])
            bld.gf2_iadd(hi, target=lo)
            prod_del(d1, lo, p2); prod_del(d0, hi, p1)   # fan-out temps cleared by measurement (0 T)
            b -= 2
        if b == 0:                 # odd leftover B[0]: A[0] ^= d0 B[0]
            ixmul(d0, Bq[0], A[0])
        bld.gf2_iadd(d1, target=s01); bld.gf2_iadd(d0, target=s01); bld.free(s01)
    else:
        for b in range(N + 1): ixmul(d0, Bq[b], A[b])
        for b in range(1, N + 1): ixmul(d1, Bq[b], A[b - 1])
    if d2 is not None:
        for b in range(2, N + 1): ixmul(d2, Bq[b], A[b - 2])

def iteration(it, inverse):
    """forward: ops in order; inverse: same ops (self-inverse) in reverse order, relabels undone."""
    ops = []
    box = {}
    A, Bq, U, V = st['A'], st['B'], st['U'], st['V']
    h = hb[it]
    def op_hb(): bld.flip_if_equal(st['B'][TOP], 0, target=h)
    def k2_init():
        if it == 0: box['k2'] = None; return
        k2 = bld.alloc_qubits(1)[0]; bld.x(h); bld.init_and(hb[it - 1], h, k2); bld.x(h); box['k2'] = k2
    def k2_del():
        k2 = box['k2']
        if k2 is None: return
        bld.x(h); bld.del_and(hb[it - 1], h, k2); bld.x(h); bld.free(k2)
    def ib_init(): box['ibs'] = inv_init(st['B'][TOP]); box['ib'] = box['ibs'][0]
    def ib_del(): inv_del(st['B'][TOP], box['ibs'])
    def d_alloc(): box['d'] = [qreg(), qreg(), qreg()]
    def d_free(): bld.free(km.array([q for r in box['d'] for q in r]))
    def d_compute_reduce(inv):
        A, Bq = st['A'], st['B']; d0, d1, d2 = box['d']; ib = box['ib']; k2 = box['k2']
        # sequential: d0 from A[TOP]; reduce d0; d1 from A[TOP-1]; reduce d1; d2 (k2) from A[TOP-2]; reduce d2
        seq = [('c', d0, TOP, None), ('r0',), ('c', d1, TOP - 1, None), ('r1',)]
        if k2 is not None: seq += [('c', d2, TOP - 2, k2), ('r2',)]
        if 'pair' in OPT:
            # pair mode needs d0 and d1 before reducing: d1 = (A[TOP-1] - d0 B[TOP-1]) / B[TOP]
            seq = [('c', d0, TOP, None), ('c1p',), ('rp',)]
            if k2 is not None: seq += [('c', d2, TOP - 2, k2), ('r2',)]
        def run(step):
            kind = step[0]
            if kind == 'c':
                _, d, pos, ctl = step
                if ctl is None: ixmul(st['A'][pos], ib, d)
                else: bld.ixor_gf2_mul(st['A'][pos], ib, target=d, field=F, control=ctl)
            elif kind == 'r0':
                for b in range(N + 1): ixmul(d0, st['B'][b], st['A'][b])
            elif kind == 'r1':
                for b in range(1, N + 1): ixmul(d1, st['B'][b], st['A'][b - 1])
            elif kind == 'r2':
                for b in range(2, N + 1): ixmul(d2, st['B'][b], st['A'][b - 2])
            elif kind == 'c1p':
                y = qreg(); bld.gf2_iadd(st['A'][TOP - 1], target=y); ixmul(d0, st['B'][TOP - 1], y)
                ixmul(y, ib, d1)
                ixmul(d0, st['B'][TOP - 1], y); bld.gf2_iadd(st['A'][TOP - 1], target=y); bld.free(y)
            elif kind == 'rp':
                reduce_A((d0, d1, None), st['A'], st['B'])
        for step in (reversed(seq) if inv else seq): run(step)
    def u_prerot(inv):
        if box['k2'] is not None: rot(box['k2'], st['U'], up=False, inv=inv)
    def u_update():
        U, V = st['U'], st['V']; d0, d1, d2 = box['d']
        for i in range(LUV - 1): ixmul(d0, V[i], U[i + 1])
        for i in range(LUV): ixmul(d1, V[i], U[i])
        if box['k2'] is not None:
            for i in range(1, LUV): ixmul(d2, V[i], U[i - 1])
    def lv_init(): box['lvs'] = inv_init(st['V'][HV]); box['lv'] = box['lvs'][0]
    def lv_del(): inv_del(st['V'][HV], box['lvs'])
    def recover(inv):
        U, V = st['U'], st['V']; d0, d1, d2 = box['d']; lv = box['lv']; k2 = box['k2']; H = HV
        def clr2():
            if k2 is None: return
            y = qreg(); bld.gf2_iadd(U[H - 1], target=y); ixmul(d0, V[H - 2], y); ixmul(d1, V[H - 1], y)
            bld.ixor_gf2_mul(y, lv, target=d2, field=F, control=k2)
            ixmul(d1, V[H - 1], y); ixmul(d0, V[H - 2], y); bld.gf2_iadd(U[H - 1], target=y); bld.free(y)
        def clr1():
            y = qreg(); bld.gf2_iadd(U[H], target=y); ixmul(d0, V[H - 1], y)
            ixmul(y, lv, d1)
            ixmul(d0, V[H - 1], y); bld.gf2_iadd(U[H], target=y); bld.free(y)
        def clr0(): ixmul(U[H + 1], lv, d0)
        seq = [clr2, clr1, clr0]
        for f in (reversed(seq) if inv else seq): f()
    def swap():
        bld.x(h)
        for i in range(N + 1): bld.cswap(h, st['A'][i], st['B'][i])
        for i in range(LUV): bld.cswap(h, st['U'][i], st['V'][i])
        bld.x(h)
    def realign(inv):
        k2 = box['k2']
        if not inv:
            st['B'] = relabel(st['B'], up=True)
            bld.x(h); rot(h, st['B'], up=True); bld.x(h)
            if k2 is not None: rot(k2, st['B'], up=True)
            bld.x(h); rot(h, st['V'], up=False); rot(h, st['U'], up=False); bld.x(h)
            if k2 is not None: rot(k2, st['U'], up=False)
        else:
            if k2 is not None: rot(k2, st['U'], up=False, inv=True)
            bld.x(h); rot(h, st['U'], up=False, inv=True); rot(h, st['V'], up=False, inv=True); bld.x(h)
            if k2 is not None: rot(k2, st['B'], up=True, inv=True)
            bld.x(h); rot(h, st['B'], up=True, inv=True); bld.x(h)
            st['B'] = relabel(st['B'], up=False)
    if not inverse:
        op_hb(); k2_init(); ib_init(); d_alloc(); d_compute_reduce(False); ib_del()
        u_prerot(False); u_update(); lv_init(); recover(False); lv_del(); d_free()
        swap(); realign(False); k2_del()
    else:
        k2_init(); realign(True); swap()
        d_alloc(); lv_init(); recover(True); lv_del(); u_update(); u_prerot(True)
        ib_init(); d_compute_reduce(True); ib_del(); d_free(); k2_del(); op_hb()

for it in range(L): iteration(it, False)

# ---------- sigma to the natural frame: rotate V down by H - deg(sigma) ----------
WC = (L + 1).bit_length() + 1
cnt = bld.alloc_qubits(WC)
def count_deg(inv):
    ops = []
    for it in range(L):
        ops.append(('q', it))
        if it > 0: ops.append(('k', it))
    for kind, it in (reversed(ops) if inv else ops):
        if kind == 'q':
            bld.x(hb[it])
            (bld.isub if inv else bld.iadd)(1, target=cnt, control=hb[it]); bld.x(hb[it])
        else:
            k2 = bld.alloc_qubits(1)[0]; bld.x(hb[it]); bld.init_and(hb[it - 1], hb[it], k2); bld.x(hb[it])
            (bld.isub if inv else bld.iadd)(1, target=cnt, control=k2)
            bld.x(hb[it]); bld.del_and(hb[it - 1], hb[it], k2); bld.x(hb[it]); bld.free(k2)
count_deg(False)
Vn = list(st['V'])
for _ in range(HV): Vn = relabel(Vn, up=False)         # down by H (free)
for t in range(WC):                                      # up by cnt (controlled rotations by 2^t)
    for _ in range(1 << t):
        if (1 << t) <= LUV: rot(cnt[t], Vn, up=True)
sig = [Vn[k] for k in range(L + 1)]
om = [st['B'][k - (L - 1) + TOP] for k in range(L)]

# ---------- root loop (per-root inverse, as v0) ----------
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
for t in reversed(range(WC)):
    for _ in range(1 << t):
        if (1 << t) <= LUV: rot(cnt[t], Vn, up=True, inv=True)
count_deg(True); bld.free(cnt)
for it in reversed(range(L)): iteration(it, True)
setconst(st['A'][TOP], 1); setconst(st['V'][HV], 1)
circ = bld.finish_circuit(); circ.to_file(OUT, format='kmb')
s = circ.operation_statistics()
print(f'b={B} n={N} m={M} opts={sorted(OPT)}: qubits {circ.num_qubits}, static Toffoli-like {s.num_toffoli_like}, ops {len(circ)}')
