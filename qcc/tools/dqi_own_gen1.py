"""(own, Q-C v1) Our own DQI MBUC decoder generator, v0 plus three switchable parts (100% our code; kickmix
CircuitBuilder primitives used as parts):
  kmul   : our own Karatsuba multiplier (base 3-term formula with 6 products; M(4)=9, M(6)=18, M(8)=27, M(12)=54
           vs kickmix 9/21/?/63) for the in-place `target ^= a*b` products of the EEA.
  window : the cofactor arrays U,V only hold indices <= s+1 before micro-step s (each step moves a cofactor index up by
           at most one, and V starts at index 1), so the cofactor products, swaps and rotations of step s touch only
           indices 0..s+2 (forward and reverse).  Proven bound, no sampling.
  pinv   : no per-root inverse.  A second synchronized EEA on (sigma, sigma') (lstop 0, 2l micro-steps, same engine)
           leaves gcd r = B[l] (a nonzero constant) and the cofactor t = V with t*sigma' = r mod sigma, so at a root
           e = omega(x) * x * t(x) / r: per root two products instead of one inverse + one product.
usage: python3.13 -I dqi_own_gen1.py <host dir> <b> <n> <m> <out.kmb> [kmul] [window] [pinv]"""
import sys, os
import numpy as np
H, B, N, M, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
OPT = set(sys.argv[6:])
sys.path[:0] = [os.path.join(H, 'kickmix')]
import kickmix as km
F = km.GF2Field(B); Q1 = (1 << B) - 1; L = N // 2
alpha = F.primitive_element
def apow(k): return F.pow(alpha, k % Q1)

# ---------- classical gauge (own GF(2) algebra) ----------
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

# ---------- own Karatsuba bilinear form for GF(2^B) ----------
def kara(n):
    """list of (amask, bmask, posmask) over n-bit operands; product poly = xor of posmask for every a.b product."""
    if n == 1: return [(1, 1, 1)]
    if n == 2: return [(1, 1, 0b011), (2, 2, 0b110), (3, 3, 0b010)]
    if n == 3:
        return [(1, 1, 0b00111), (2, 2, 0b01110), (4, 4, 0b11100), (3, 3, 0b00010), (5, 5, 0b00100), (6, 6, 0b01000)]
    h = (n + 1) // 2; lo = (1 << h) - 1; out = []
    for a, b, p in kara(h): out.append((a, b, p ^ (p << h)))                       # P0: x^0 and x^h
    for a, b, p in kara(n - h): out.append((a << h, b << h, (p << h) ^ (p << 2 * h)))  # P2: x^h and x^2h
    def fold(m): return (m & lo) | ((m & lo) << h)                                  # a0 + a1 (a1 padded)
    for a, b, p in kara(h):
        fa = fold(a) & ((1 << n) - 1); fb = fold(b) & ((1 << n) - 1)
        out.append((fa, fb, p << h))
    return out
def xpow_mod(p):   # x^p mod field polynomial, as bit mask
    return F.pow(2, p) if p else 1
KARA = []
for a, b, p in kara(B):
    o = 0
    for k in range(2 * B):
        if (p >> k) & 1: o ^= xpow_mod(k)
    if o: KARA.append((a, b, o))

if os.environ.get('DQI_COUNT'):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from dqi_own_count import CountingBuilder; bld = CountingBuilder()
else:
    bld = km.CircuitBuilder()
S = [bld.create_quantum_register(B, f'S{i}') for i in range(N)]
E = [bld.create_classical_register(B, f'E{j}') for j in range(M)]
def qreg(): return bld.alloc_qubits(B)

def own_ixor_mul(x, y, t):
    """t ^= x*y with our Karatsuba form: one CCX per product, product fan-out by a temp and MBU."""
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

# ---------- gauge ----------
g = bld.alloc_bits(N * B)
mJ0 = [E[j][k] for j in J0 for k in range(B)]
for r in range(N * B):
    for c in np.flatnonzero(Kmat[r]): bld.cx(mJ0[int(c)], g[r])
for i in range(N):
    for r in range(B):
        bld.push_condition(g[i * B + r]); bld.z(S[i][r]); bld.pop_condition()

def setconst(reg, v):
    for k in range(len(reg)):
        if (v >> k) & 1: bld.x(reg[k])

class EEA:
    """synchronized EEA engine on index-aligned arrays (A,U map i=j-dA+top; B,V map i=j-dB+top). Counters hold d+off."""
    def __init__(self, A, Barr, U, V, top, lstop, off, wd):
        self.A, self.B, self.U, self.V, self.top, self.lstop, self.off = A, Barr, U, V, top, lstop, off
        self.dA = bld.alloc_qubits(wd); self.dB = bld.alloc_qubits(wd); self.hist = []
    def init_counters(self, dA, dB):
        self.c0 = (dA + self.off, dB + self.off); setconst(self.dA, self.c0[0]); setconst(self.dB, self.c0[1])
    def clear_counters(self):
        setconst(self.dA, self.c0[0]); setconst(self.dB, self.c0[1]); bld.free(self.dA); bld.free(self.dB)
    def win(self, s):
        return len(self.U) if 'window' not in OPT else min(len(self.U), s + 3)
    def step(self, s, h, inverse):
        A, Bq, U, V, dA, dB, TOP = self.A, self.B, self.U, self.V, self.dA, self.dB, self.top
        hact, hb, hsw, hc = h; W = self.win(s); box = {}
        def flags_act():
            t1, t2, x = bld.alloc_qubits(3)
            bld.flip_if_less_than(dA, self.lstop + self.off, target=t1); bld.flip_if_less_than(dA, dB, target=t2)
            bld.init_and(t1, t2, x); bld.cx(x, hact); bld.x(hact)
            bld.del_and(t1, t2, x); bld.flip_if_less_than(dA, dB, target=t2)
            bld.flip_if_less_than(dA, self.lstop + self.off, target=t1); bld.free(km.array([t1, t2, x]))
        def flags_b():
            z = bld.alloc_qubits(1)[0]
            bld.flip_if_equal(Bq[TOP], 0, target=z); bld.ccx(hact, z, hb); bld.flip_if_equal(Bq[TOP], 0, target=z)
            bld.free(z)
        def fr_init():
            fr = bld.alloc_qubits(1)[0]; bld.x(hb); bld.init_and(hact, hb, fr); bld.x(hb); box['fr'] = fr
        def fr_del():
            fr = box['fr']; bld.x(hb); bld.del_and(hact, hb, fr); bld.x(hb); bld.free(fr)
        def flags_sw():
            fr = box['fr']; t3, t4 = bld.alloc_qubits(2)
            bld.flip_if_less_than(dA, dB, target=t3); bld.flip_if_equal(A[TOP], 0, target=t4); bld.x(t4)
            bld.multi_controlled_x(km.array([fr, t3, t4]), hsw)
            bld.x(t4); bld.flip_if_equal(A[TOP], 0, target=t4); bld.flip_if_less_than(dA, dB, target=t3)
            bld.free(km.array([t3, t4]))
        def swap():
            for i in range(len(A)): bld.cswap(hsw, A[i], Bq[i])
            for i in range(W): bld.cswap(hsw, U[i], V[i])
            bld.cswap(hsw, dA, dB)
        def coef():
            fr = box['fr']; I = bld.init_gf2_inverse(Bq[TOP], field=F)
            bld.ixor_gf2_mul(A[TOP], I, target=hc, field=F, control=fr)
            bld.del_gf2_inverse(Bq[TOP], target=I, field=F); bld.free(I)
        def reduce():
            for i in range(len(A)): ixmul(hc, Bq[i], A[i])
            for i in range(W): ixmul(hc, V[i], U[i])
        def rot(ctrl, arrs, inv):
            for arr in arrs:
                pairs = [(i, i - 1) for i in range(len(arr) - 1, 0, -1)]
                if inv: pairs = pairs[::-1]
                for a, b in pairs: bld.cswap(ctrl, arr[a], arr[b])
        def shift(inv):
            fr = box['fr']; Uw, Vw = U[:min(len(U), W + 1)], V[:min(len(V), W + 1)]
            if not inv:
                rot(fr, [A, Uw], False); bld.isub(1, target=dA, control=fr)
                rot(hb, [Bq, Vw], False); bld.isub(1, target=dB, control=hb)
            else:
                bld.iadd(1, target=dB, control=hb); rot(hb, [Bq, Vw], True)
                bld.iadd(1, target=dA, control=fr); rot(fr, [A, Uw], True)
        if not inverse:
            flags_act(); flags_b(); fr_init(); flags_sw(); swap(); coef(); reduce(); shift(False); fr_del()
        else:
            fr_init(); shift(True); reduce(); coef(); swap(); flags_sw(); fr_del(); flags_b(); flags_act()
    def run(self, nsteps):
        for s in range(nsteps):
            hq = bld.alloc_qubits(3); hc = qreg(); h = (hq[0], hq[1], hq[2], hc); self.hist.append(h)
            self.step(s, h, inverse=False)
    def undo(self):
        for s in range(len(self.hist) - 1, -1, -1):
            h = self.hist[s]; self.step(s, h, inverse=True); bld.free(km.array(list(h[:3]) + list(h[3])))
        self.hist = []

# ---------- main EEA on (x^n, S) ----------
A = [qreg() for _ in range(N + 1)]; Barr = [qreg()] + S
U = [qreg() for _ in range(N + 2)]; V = [qreg() for _ in range(N + 2)]
main = EEA(A, Barr, U, V, N, L, 0, (N + 2).bit_length() + 1)
setconst(A[N], 1); setconst(V[1], 1); main.init_counters(N, N - 1)
main.run(N)
sig = [U[k + N - L + 1] for k in range(L + 1)]
om = [A[k + N - L + 1] for k in range(L)]

# ---------- optional second EEA on (sigma, sigma') ----------
if 'pinv' in OPT:
    A2 = [qreg() for _ in range(L + 1)]; B2 = [qreg() for _ in range(L + 1)]
    U2 = [qreg() for _ in range(2 * L + 2)]; V2 = [qreg() for _ in range(2 * L + 2)]
    for k in range(L + 1): bld.gf2_iadd(sig[k], target=A2[k])            # A2 = sigma (dA = l)
    for k in range(1, L + 1, 2): bld.gf2_iadd(sig[k], target=B2[k])      # B2[j+1] = sigma'_j = sigma_{j+1}, j even
    setconst(V2[1], 1)
    sub = EEA(A2, B2, U2, V2, L, 0, 1, (2 * L + 3).bit_length() + 1)
    sub.init_counters(L, L - 1); sub.run(2 * L)
    tco = [V2[j + L] for j in range(L)]                                   # t_j (final dB = 0), r = B2[L]
    rinv = bld.init_gf2_inverse(B2[L], field=F)

# ---------- root loop ----------
mp = bld.alloc_bits(B); cur = 0
evals = [(sig, 1, L + 1), (om, 1, L)] + ([(tco, 1, L)] if 'pinv' in OPT else [])
for j in ROOTS:
    for arr, k0, kn in evals:
        for k in range(k0, kn): bld.gf2_imul(apow(-k * (j - cur)), target=arr[k], field=F)
    cur = j
    for k in range(B):
        bld.cx(E[j][k], mp[k])
        for r in np.flatnonzero(Gt[j][:, k]): bld.cx(g[int(r)], mp[k])
    odd = [k for k in range(3, L + 1, 2)]; even = [k for k in range(2, L + 1, 2)]
    seq = [('o', k) for k in odd] + [('e', 1)] + [('e', k) for k in even] + [('w', k) for k in range(1, L)]
    if 'pinv' in OPT: seq += [('t', k) for k in range(1, L)]
    def sums(inv=False):
        for kind, k in (reversed(seq) if inv else seq):
            if kind == 'o': bld.gf2_iadd(sig[k], target=sig[1])
            elif kind == 'e': bld.gf2_iadd(sig[k], target=sig[0])
            elif kind == 'w': bld.gf2_iadd(om[k], target=om[0])
            else: bld.gf2_iadd(tco[k], target=tco[0])
    sums()
    Ev, Ov, Wv = sig[0], sig[1], om[0]
    if 'pinv' in OPT:
        P1 = bld.init_gf2_mul(Wv, tco[0], field=F); P = bld.init_gf2_mul(P1, rinv, field=F)   # e = omega(x) t(x) / r
    else:
        invO = bld.init_gf2_inverse(Ov, field=F); P = bld.init_gf2_mul(Wv, invO, field=F)
        bld.gf2_imul(apow(-j), target=P, field=F)
    pb = bld.alloc_qubits(1)[0]; z = bld.alloc_qubits(1)[0]
    def parity():
        for k in range(B):
            bld.push_condition(mp[k]); bld.cx(P[k], pb); bld.pop_condition()
    parity(); bld.flip_if_equal(Ev, 0, target=z); bld.cz(z, pb); bld.flip_if_equal(Ev, 0, target=z); parity()
    bld.free(km.array([pb, z]))
    if 'pinv' not in OPT: bld.gf2_idiv(apow(-j), target=P, field=F)
    if 'pinv' in OPT:
        bld.del_gf2_mul(P1, rinv, target=P, field=F); bld.free(P)
        bld.del_gf2_mul(Wv, tco[0], target=P1, field=F); bld.free(P1)
    else:
        bld.del_gf2_mul(Wv, invO, target=P, field=F); bld.free(P)
        bld.del_gf2_inverse(Ov, target=invO, field=F); bld.free(invO)
    sums(inv=True); bld.bit_store(mp, False)
for arr, k0, kn in evals:
    for k in range(k0, kn): bld.gf2_imul(apow(k * cur), target=arr[k], field=F)

if 'pinv' in OPT:
    bld.del_gf2_inverse(B2[L], target=rinv, field=F); bld.free(rinv)
    sub.undo(); setconst(V2[1], 1); sub.clear_counters()
    for k in range(1, L + 1, 2): bld.gf2_iadd(sig[k], target=B2[k])
    for k in range(L + 1): bld.gf2_iadd(sig[k], target=A2[k])
main.undo(); setconst(A[N], 1); setconst(V[1], 1); main.clear_counters()
circ = bld.finish_circuit(); circ.to_file(OUT, format='kmb')
st = circ.operation_statistics()
print(f'b={B} n={N} m={M} opts={sorted(OPT)}: qubits {circ.num_qubits}, static Toffoli-like {st.num_toffoli_like}, ops {len(circ)}')
