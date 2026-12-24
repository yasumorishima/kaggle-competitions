"""(own, invsqrt in-place line, step 1) Normalisation, then an in-place non-restoring square root on the x register:
M = x << 2s  ->  x[0:12] = r, x[12:22] = q_0..q_9  with q = isqrt(M) (q_10 = 1 is implicit) and r = M - q^2 in [0, 2q].
100% our code (the normalisation and the adder are our own, from inv_own_build2.py); no public circuit or code used.

Square root (own derivation, exact model in scratchpad inplace/sqrt_model.py): with Qs the root bits above i,
    step i = 9..0:  if R >= 0: R -= (4 Qs + 1) 4^i  else  R += (4 Qs + 3) 4^i ;   q_i = (R >= 0)
One plain adder per step on bits [2i, 14+i) (complement trick for the subtract), the sign above it becomes a copy and
is cleared, freeing one qubit per step that then stores the previous root bit.  Final fix: if R < 0, R += 2q + 1.
usage: python3.13 -I inv_own_inplace.py <kickmix dir> out.kmb [roundtrip]
   roundtrip: append the exact inverse and the un-normalisation (x restored, scratch clean) for checking.
"""
import sys, os
KM = sys.argv[1]
sys.path[:0] = [KM, os.path.dirname(os.path.abspath(__file__))]
import kickmix as km

OUT = sys.argv[2]; OPT = set(sys.argv[3:])
bld = km.CircuitBuilder()
x = bld.create_quantum_register(22, 'x')

# ---------- normalisation (own, as in inv_own_build2.py with nshift) ----------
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


def own_add(off, tgt, inverse=False):
    """tgt += off (or -= off if inverse) mod 2^len(tgt); own ripple adder, AND carries cleared by measurement."""
    if inverse:
        for q in tgt: bld.x(q)
    n, m = len(tgt), len(off)
    cs = bld.alloc_qubits(n - 1) if n > 1 else []
    c = lambda i: cs[i - 1]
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
    if inverse:
        for q in tgt: bld.x(q)


def norm(inverse=False):
    for a, b in (reversed(SH) if inverse else SH):
        if inverse:
            cshift(a, s[b], inverse=True); zero_flag(a, s[b])
        else:
            zero_flag(a, s[b]); cshift(a, s[b])


# ---------- in-place square root ----------
# The square root is written as a list of reversible actions so that its exact inverse is the reversed list with each
# action inverted (adder <-> subtractor, init_and <-> del_and, alloc <-> free).  Qubits are named slots.
SL = {}


def q_(n):
    return SL[n] if isinstance(n, str) else n


def run(acts, inverse=False):
    for a in (reversed(acts) if inverse else acts):
        op = a[0]
        if op == 'alloc' or op == 'free':
            if (op == 'alloc') != inverse:
                SL[a[1]] = bld.alloc_qubits(1)[0]
            else:
                bld.free([SL.pop(a[1])])
        elif op == 'x': bld.x(q_(a[1]))
        elif op == 'cx': bld.cx(q_(a[1]), q_(a[2]))
        elif op == 'and':
            (bld.del_and if inverse else bld.init_and)(q_(a[1]), q_(a[2]), q_(a[3]))
        elif op == 'unand':
            (bld.init_and if inverse else bld.del_and)(q_(a[1]), q_(a[2]), q_(a[3]))
        elif op == 'add':                        # ('add', off names, tgt names, subtract?)
            own_add([q_(v) for v in a[1]], [q_(v) for v in a[2]], inverse=(a[3] != inverse))
        else: raise ValueError(op)


def sqrt_acts():
    A = [('alloc', 'one'), ('x', 'one'), ('alloc', 'sg')]
    R = list(x) + ['sg']
    A.append(('add', ['one'], R[20:22], True))   # step 10: R = M - 2^20 >= 0
    Q = {}; hold = None
    for i in range(9, -1, -1):
        wb = 14 + i
        tgt = R[2 * i:wb]
        if i == 9:
            A += [('alloc', 'z'), ('add', ['one', 'z', 'one'], tgt, True), ('free', 'z')]   # (4*1 + 1) 4^9
        else:                                    # hold = q_(i+1); previous sign c = NOT hold
            upper = [hold] + [Q[j] for j in range(i + 2, 10)] + ['one']
            A += [('alloc', 'cpy'), ('cx', hold, 'cpy'), ('x', 'cpy')]          # cpy = c (operand bit 1)
            A += [('cx', hold, t) for t in tgt] + [('add', ['one', 'cpy'] + upper, tgt, False)] + \
                 [('cx', hold, t) for t in tgt]
            A += [('x', 'cpy'), ('cx', hold, 'cpy'), ('free', 'cpy')]
        A.append(('cx', R[wb - 2], R[wb - 1]))   # clear the sign copy
        if i != 9:
            A += [('cx', hold, R[wb - 1]), ('cx', R[wb - 1], hold), ('free', hold)]
            Q[i + 1] = R[wb - 1]
        hold = f'h{i}'
        A += [('alloc', hold), ('cx', R[wb - 2], hold), ('x', hold)]   # q_i = NOT sign
    # final fix: if R < 0 (q_0 = 0): R += 2q + 1 on R[0:13]
    A.append(('x', hold))                        # hold = NOT q_0
    for j in range(1, 10):
        A += [('alloc', f'a{j}'), ('and', hold, Q[j], f'a{j}')]
    A.append(('add', [hold, 'sg'] + [f'a{j}' for j in range(1, 10)] + [hold], R[0:13], False))
    for j in range(9, 0, -1):
        A += [('unand', hold, Q[j], f'a{j}'), ('free', f'a{j}')]
    A.append(('x', hold))                        # hold = q_0 again; R >= 0 so R[12] = 0
    A += [('cx', hold, R[12]), ('cx', R[12], hold), ('free', hold)]
    A += [('free', 'sg')]
    return A


def div_acts(k):
    """S2 (own): in place, (r 2^k, q) -> (d = floor(r 2^k / q), rem = r 2^k mod q), non-restoring like the root:
    step j = k+1..0: if R >= 0: R -= q 2^j else R += q 2^j ; d_j = (R >= 0); final: if R < 0: R += q.
    Register: k new low qubits + r (x[0:12]) + a sign; afterwards rem in R[0:11], d_j in R[11 + j].
    """
    A = []
    newq = [f'n{i}' for i in range(k)]
    A += [('alloc', n) for n in newq] + [('alloc', 'dsg')]
    R = newq + list(x[0:12]) + ['dsg']
    qd = list(x[12:22]) + ['one']             # divisor q (11 bits, q_10 = 1)
    hold = None
    for j in range(k + 1, -1, -1):
        wb = k + 13 if j == k + 1 else j + 13
        tgt = R[j:wb]
        if j == k + 1:
            A.append(('add', qd, tgt, True))   # previous sign 0: subtract
        else:
            A += [('cx', hold, t) for t in tgt] + [('add', qd, tgt, False)] + [('cx', hold, t) for t in tgt]
            A.append(('cx', R[wb - 2], R[wb - 1]))                 # clear the sign copy
            A += [('cx', hold, R[wb - 1]), ('cx', R[wb - 1], hold), ('free', hold)]
        hold = f'd{j}'
        top = wb - 1 if j == k + 1 else wb - 2
        A += [('alloc', hold), ('cx', R[top], hold), ('x', hold)]  # d_j = NOT sign
    # final fix: if R < 0 (d_0 = 0): R += q on R[0:12]
    A.append(('x', hold))
    for i in range(10):
        A += [('alloc', f'b{i}'), ('and', hold, qd[i], f'b{i}')]
    A.append(('add', [f'b{i}' for i in range(10)] + [hold], R[0:12], False))
    for i in range(9, -1, -1):
        A += [('unand', hold, qd[i], f'b{i}'), ('free', f'b{i}')]
    A.append(('x', hold))
    A += [('cx', hold, R[11]), ('cx', R[11], hold), ('free', hold)]
    return A, R


bld.info_tag('@stage:norm'); norm()
bld.info_tag('@stage:sqrt'); ACTS = sqrt_acts()
S2K = [int(o[3:]) for o in OPT if o.startswith('s2=')]
if S2K:
    DA, DR = div_acts(S2K[0]); ACTS = ACTS + DA
ACTS = ACTS + [('x', 'one'), ('free', 'one')]
UPTO = [int(o[5:]) for o in OPT if o.startswith('upto=')]
if UPTO: ACTS = ACTS[:UPTO[0]]
run(ACTS)
if S2K and 'roundtrip' not in OPT:            # physical qubits of the S2 register for the checker
    import json
    json.dump([int(str(q_(v)).strip('q()')) if not isinstance(v, str) else int(str(SL[v]).strip('q()')) for v in DR],
              open(OUT + '.layout.json', 'w'))
if 'roundtrip' in OPT:
    bld.info_tag('@stage:unsqrt'); run(ACTS, inverse=True)
    bld.info_tag('@stage:unnorm'); norm(inverse=True)
circ = bld.finish_circuit()
st = circ.operation_statistics()
print(f'inplace step1 opts={sorted(OPT)}: Q={circ.num_qubits} Toffoli={st.num_toffoli_like}')
circ.to_file(OUT, format='kmb')
