"""(own, Q-C v0) Our own DQI MBUC decoder circuit generator (100% our code; kickmix CircuitBuilder primitives as parts).

Design (see qcc/CLAUDE.md, Q-C):
  * classical gauge: g = K * M[J0] (classical bits) zeroes the MBUC word on n positions J0; phase (-1)^<g,S> is a
    classically controlled Z on the syndrome qubits; the remaining roots use M'_j = M_j xor G_j^T g.
  * synchronized EEA in n fixed micro-steps on index-aligned arrays (A,U | B,V share the maps i = j - dA + n and
    i = j - dB + n), B lives on the syndrome registers (in place).  Micro-step (classical model in
    dqi_own_eea_model.py / checked to give sigma = U, omega = A exactly with final dA = l-1):
        act = not(dA < l and dA < dB);  bcase = act and B_top == 0  (B shifts, dB -= 1)
        otherwise: swap (A,U,dA)<->(B,V,dB) if dA < dB and A_top != 0; c = A_top / B_top; A -= c B; U -= c V; A,U shift.
    v0 keeps per-step history (act, bcase, swap, c) and undoes the whole EEA in reverse at the end (Bennett);
    the history-free version (quotient recovered from the cofactors) is the next milestone.
  * root loop over j not in J0: sigma_k, omega_k scaled in place by alpha^{-kj} (CNOT only); E = sigma(x) in place on
    sigma_0, O = odd part on sigma_1, W = omega(x) on omega_0; e = W * x / O; phase (-1)^{[E=0] * <M'_j, e>}.
usage: python3.13 -I dqi_own_gen.py <host dir> <b> <n> <m> <out.kmb>"""
import sys, os
import numpy as np
H, B, N, M, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.dirname(os.path.abspath(__file__))]
import kickmix as km
F = km.GF2Field(B); Q1 = (1 << B) - 1; L = N // 2
alpha = F.primitive_element
def apow(k): return F.pow(alpha, k % Q1)

# ---------- classical gauge matrices (our own GF(2) algebra) ----------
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
Gt = {j: np.vstack([mulmat(apow((i + 1) * j)) for i in range(N)]) for j in range(M)}      # (nB x B)
Kmat = gf2_solve(np.hstack([Gt[j] for j in J0]).T.copy(), np.eye(N * B, dtype=np.uint8))  # g = K @ M[J0]

bld = km.CircuitBuilder()
S = [bld.create_quantum_register(B, f'S{i}') for i in range(N)]
E = [bld.create_classical_register(B, f'E{j}') for j in range(M)]
def qreg(): return bld.alloc_qubits(B)

# ---------- gauge ----------
g = bld.alloc_bits(N * B)
mJ0 = [E[j][k] for j in J0 for k in range(B)]
for r in range(N * B):
    for c in np.flatnonzero(Kmat[r]): bld.cx(mJ0[int(c)], g[r])
for i in range(N):
    for r in range(B):
        bld.push_condition(g[i * B + r]); bld.z(S[i][r]); bld.pop_condition()

# ---------- EEA state ----------
WD = (N + 2).bit_length() + 1
A = [qreg() for _ in range(N + 1)]                  # A_arr[0..n]
Barr = [qreg()] + S                                  # B_arr[0] spare, B_arr[i] = S_{i-1}
U = [qreg() for _ in range(N + 2)]                   # U_arr[0..n+1]
V = [qreg() for _ in range(N + 2)]
dA = bld.alloc_qubits(WD); dB = bld.alloc_qubits(WD)
def setconst(reg, v):
    for k in range(len(reg)):
        if (v >> k) & 1: bld.x(reg[k])
setconst(A[N], 1); setconst(V[1], 1); setconst(dA, N); setconst(dB, N - 1)
TOP = N

def rot_up(ctrl, arrs, inverse=False):
    for arr in arrs:
        pairs = [(i, i - 1) for i in range(len(arr) - 1, 0, -1)]
        if inverse: pairs = pairs[::-1]
        for a, b in pairs: bld.cswap(ctrl, arr[a], arr[b])

def micro_step(h, inverse):
    hact, hb, hsw, hc = h
    ops = []
    def flags_act():
        t1, t2, x = bld.alloc_qubits(3)
        bld.flip_if_less_than(dA, L, target=t1); bld.flip_if_less_than(dA, dB, target=t2)
        bld.init_and(t1, t2, x); bld.cx(x, hact); bld.x(hact)
        bld.del_and(t1, t2, x); bld.flip_if_less_than(dA, dB, target=t2); bld.flip_if_less_than(dA, L, target=t1)
        bld.free(km.array([t1, t2, x]))
    def flags_b():
        z = bld.alloc_qubits(1)[0]
        bld.flip_if_equal(Barr[TOP], 0, target=z); bld.ccx(hact, z, hb); bld.flip_if_equal(Barr[TOP], 0, target=z)
        bld.free(z)
    fr_box = {}
    def fr_init():
        fr = bld.alloc_qubits(1)[0]; bld.x(hb); bld.init_and(hact, hb, fr); bld.x(hb); fr_box['q'] = fr
    def fr_del():
        fr = fr_box['q']; bld.x(hb); bld.del_and(hact, hb, fr); bld.x(hb); bld.free(fr)
    def flags_sw():
        fr = fr_box['q']; t3, t4 = bld.alloc_qubits(2)
        bld.flip_if_less_than(dA, dB, target=t3); bld.flip_if_equal(A[TOP], 0, target=t4); bld.x(t4)
        bld.multi_controlled_x(km.array([fr, t3, t4]), hsw)
        bld.x(t4); bld.flip_if_equal(A[TOP], 0, target=t4); bld.flip_if_less_than(dA, dB, target=t3)
        bld.free(km.array([t3, t4]))
    def swap():
        for i in range(N + 1): bld.cswap(hsw, A[i], Barr[i])
        for i in range(N + 2): bld.cswap(hsw, U[i], V[i])
        bld.cswap(hsw, dA, dB)
    def coef():
        fr = fr_box['q']
        I = bld.init_gf2_inverse(Barr[TOP], field=F)
        bld.ixor_gf2_mul(A[TOP], I, target=hc, field=F, control=fr)
        bld.del_gf2_inverse(Barr[TOP], target=I, field=F); bld.free(I)
    def reduce():
        for i in range(N + 1): bld.ixor_gf2_mul(hc, Barr[i], target=A[i], field=F)
        for i in range(N + 2): bld.ixor_gf2_mul(hc, V[i], target=U[i], field=F)
    def shift(inv):
        fr = fr_box['q']
        if not inv:
            rot_up(fr, [A, U]); bld.isub(1, target=dA, control=fr)
            rot_up(hb, [Barr, V]); bld.isub(1, target=dB, control=hb)
        else:
            bld.iadd(1, target=dB, control=hb); rot_up(hb, [Barr, V], inverse=True)
            bld.iadd(1, target=dA, control=fr); rot_up(fr, [A, U], inverse=True)
    if not inverse:
        flags_act(); flags_b(); fr_init(); flags_sw(); swap(); coef(); reduce(); shift(False); fr_del()
    else:
        fr_init(); shift(True); reduce(); coef(); swap(); flags_sw(); fr_del(); flags_b(); flags_act()

hist = []
for s in range(N):
    hq = bld.alloc_qubits(3); hc = qreg()
    h = (hq[0], hq[1], hq[2], hc); hist.append(h)
    micro_step(h, inverse=False)

# ---------- root loop ----------
sig = [U[k + N - L + 1] for k in range(L + 1)]       # sigma_k (scaled), k = 0..l
om = [A[k + N - L + 1] for k in range(L)]            # omega_k, k = 0..l-1
mp = bld.alloc_bits(B)
cur = 0
for j in ROOTS:
    for k in range(1, L + 1): bld.gf2_imul(apow(-k * (j - cur)), target=sig[k], field=F)
    for k in range(1, L): bld.gf2_imul(apow(-k * (j - cur)), target=om[k], field=F)
    cur = j
    # classical M'_j = M_j xor Gt[j]^T g
    for k in range(B):
        bld.cx(E[j][k], mp[k])
        for r in np.flatnonzero(Gt[j][:, k]): bld.cx(g[int(r)], mp[k])
    odd = [k for k in range(3, L + 1, 2)]; even = [k for k in range(2, L + 1, 2)]
    def sums(inv=False):
        seq = [('o', k) for k in odd] + [('e', 1)] + [('e', k) for k in even] + [('w', k) for k in range(1, L)]
        for kind, k in (reversed(seq) if inv else seq):
            if kind == 'o': bld.gf2_iadd(sig[k], target=sig[1])
            elif kind == 'e': bld.gf2_iadd(sig[k], target=sig[0])
            else: bld.gf2_iadd(om[k], target=om[0])
    sums()
    Ev, Ov, Wv = sig[0], sig[1], om[0]
    invO = bld.init_gf2_inverse(Ov, field=F)
    P = bld.init_gf2_mul(Wv, invO, field=F)
    bld.gf2_imul(apow(-j), target=P, field=F)
    pb = bld.alloc_qubits(1)[0]; z = bld.alloc_qubits(1)[0]
    def parity():
        for k in range(B):
            bld.push_condition(mp[k]); bld.cx(P[k], pb); bld.pop_condition()
    parity()
    bld.flip_if_equal(Ev, 0, target=z); bld.cz(z, pb); bld.flip_if_equal(Ev, 0, target=z)
    parity()
    bld.free(km.array([pb, z]))
    bld.gf2_idiv(apow(-j), target=P, field=F)
    bld.del_gf2_mul(Wv, invO, target=P, field=F); bld.free(P)
    bld.del_gf2_inverse(Ov, target=invO, field=F); bld.free(invO)
    sums(inv=True)
    bld.bit_store(mp, False)
for k in range(1, L + 1): bld.gf2_imul(apow(k * cur), target=sig[k], field=F)
for k in range(1, L): bld.gf2_imul(apow(k * cur), target=om[k], field=F)

# ---------- undo the EEA ----------
for h in reversed(hist):
    micro_step(h, inverse=True)
    bld.free(km.array(list(h[:3]) + list(h[3])))
setconst(A[N], 1); setconst(V[1], 1); setconst(dA, N); setconst(dB, N - 1)
circ = bld.finish_circuit()
circ.to_file(OUT, format='kmb')
st = circ.operation_statistics()
print(f'b={B} n={N} m={M}: qubits {circ.num_qubits}, static Toffoli-like {st.num_toffoli_like}, ops {len(circ)}')
