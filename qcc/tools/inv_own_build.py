"""(own, invsqrt I-own v1) Builds the kickmix circuit of the Horner design modelled in inv_own_horner.py
(100% our code: our design, our tables, our gate sequence; kickmix library primitives such as iadd/isub, lookup,
controlled rotation of registers and multi_controlled_x are used as parts, as in the DQI Q-C work).

Stages (forward, then phase, then exact reverse):
  N  normalise x in place: for a = 16, 8, 4, 2: s_bit = [top a bits of x are 0]; if s_bit: rotate x left by a.
  L  one lookup of the packed word (C_p .. C_0) on the top K bits of x_norm into the registers R_p .. R_0.
  H  Horner: R_k -= t_i * (R_(k+1) >> sh) as one controlled subtraction per useful bit t_i of x_norm.
  S  extend R_0 by 10 clean qubits and rotate left by s (binary s register), so qubit q has weight 2^(q-F0-10) turns.
  P  one Z_POW per qubit with weight 2^-k, k >= 1 (k = 1, 2, 3 are Z, S, T; the rest rotations).
  then S^-1, H^-1, L^-1 (measurement-based del_lookup), N^-1.
Options:
  ownlut  own unary iteration over the 3*2^(K-2) valid addresses (instead of kickmix init_lookup over 2^K)
  split   level k rows only touch the low SPLIT[k] = bitlen(max P_k) bits of R_k plus a borrow qubit; the high part
          takes the borrow once (P_k = C_k - R_k is small, so the ripple width drops from WID to ~SPLIT+1)
  sep     packed (R_p, R_p-1) lookup, delete R_p after level p-1, separate lookups for lower levels (fewer live qubits)
  lean / leanK  own Cuccaro-type controlled add (one carry ancilla + zero-extension) for all / level-K rows
  acct    print the Toffoli count per stage
Best measured (12-21): K=10 p=2 F=8 19 28 lowcut 37 'ownlut split': organiser's verifier PASS on every x x 4 shots,
  Q 102, Toffoli 2,875, T 1, rotations 34, score 318,192.
usage: python3.13 -I inv_own_build.py <kickmix dir> K p F_p .. F_0 lowcut out.kmb [options]
"""
import sys, os
KM = sys.argv[1]
sys.path[:0] = [KM, os.path.dirname(os.path.abspath(__file__))]
import numpy as np
import kickmix as km
import inv_own_horner as HM

K, P = int(sys.argv[2]), int(sys.argv[3])
F = list(map(int, sys.argv[4:5 + P]))[::-1]
LOWCUT = int(sys.argv[5 + P]); OUT = sys.argv[6 + P]; OPT = set(sys.argv[7 + P:])
NT = 22 - K
C = HM.recenter(K, P, F, HM.fit_tables(K, P, F))
WID = [int(C[k].max()).bit_length() for k in range(P + 1)]
WID[0] = max(WID[0], F[0] + 1)


def level_products():
    """max over every valid M of P_k = C_k[a] - R_k (the Horner subtraction total of level k)."""
    M = np.arange(1 << 20, 1 << 22, dtype=np.int64)
    a = M >> NT; t = M & ((1 << NT) - 1)
    Rn = C[P][a].copy(); out = {}
    for k in range(P - 1, -1, -1):
        acc = np.zeros_like(M)
        for i in range(NT):
            sh = 20 + F[k + 1] - F[k] - i
            if sh >= 63: continue
            acc += ((t >> i) & 1) * ((Rn >> sh) if sh >= 0 else (Rn << -sh))
        out[k] = int(acc.max()); Rn = C[k][a] - acc
    return out


PMAX = level_products()
SPLIT = {k: PMAX[k].bit_length() for k in PMAX} if 'split' in OPT else {}

bld = km.CircuitBuilder()
x = bld.create_quantum_register(22, 'x')


# ---------- own lean controlled add/subtract (Cuccaro ripple, one carry ancilla) ----------
def lean_cadd(off, tgt, ctl):
    """tgt += ctl * off (mod 2^len(tgt)); off is zero-extended with clean ancillas to len(tgt).
    Per bit: uncontrolled MAJ, then an UMA whose sum write is made conditional on ctl
    (UMA = MAJ^-1 except the last CX; b ^= a (+) ctl*(a (+) c)): 3 Toffoli-like gates per bit, 1 + (n-m) ancillas."""
    n, m = len(tgt), len(off)
    assert m <= n
    ext = bld.alloc_qubits(n - m + 1)
    c0 = ext[n - m]
    a = list(off) + list(ext[:n - m])
    b = list(tgt)
    cw = [c0] + a[:-1]                         # carry wire into bit j
    for j in range(n - 1):
        bld.cx(a[j], b[j]); bld.cx(a[j], cw[j]); bld.ccx(cw[j], b[j], a[j])
    j = n - 1                                  # top bit: b ^= ctl * (a (+) carry)
    bld.cx(cw[j], a[j]); bld.ccx(ctl, a[j], b[j]); bld.cx(cw[j], a[j])
    for j in range(n - 2, -1, -1):
        bld.ccx(cw[j], b[j], a[j])
        bld.cx(a[j], b[j])
        bld.ccx(ctl, cw[j], b[j]); bld.cx(a[j], cw[j])
    bld.free(ext)


def lean_csub(off, tgt, ctl):
    for q in tgt: bld.x(q)
    lean_cadd(off, tgt, ctl)
    for q in tgt: bld.x(q)


LEAN_LEVELS = set()
for o in OPT:
    if o.startswith('lean'):
        LEAN_LEVELS |= set(range(P)) if o == 'lean' else {int(c) for c in o[4:]}


def csub(off, tgt, ctl, level, inverse=False):
    if level in LEAN_LEVELS:
        (lean_cadd if inverse else lean_csub)(off, tgt, ctl)
    elif inverse:
        bld.iadd(off, target=tgt, control=ctl)
    else:
        bld.isub(off, target=tgt, control=ctl)


# ---------- N: normalisation ----------
s = bld.alloc_qubits(4)
SH = [(16, 3), (8, 2), (4, 1), (2, 0)]


def zero_flag(a, tgt):
    top = x[22 - a:22]
    for q in top: bld.x(q)
    bld.multi_controlled_x(top, tgt)
    for q in top: bld.x(q)


bld.info_tag('@stage:norm')
for a, b in SH:
    zero_flag(a, s[b])
    bld.left_rotate(x, a, control=s[b])

# ---------- L / H: lookups and Horner ----------
addr = x[22 - K:22]
R = [None] * (P + 1)


def make_table(ks):
    offs = np.cumsum([0] + [WID[k] for k in ks])
    table = [0] * (1 << K)
    for adr in range(1 << (K - 2), 1 << K):
        w = 0
        for j, k in enumerate(ks):
            w |= int(C[k][adr]) << int(offs[j])
        table[adr] = w
    return table


def tgt_of(ks):
    return km.array([q for k in ks for q in R[k]])


def load(ks):
    for k in ks:
        R[k] = bld.alloc_qubits(WID[k])
    table, tg = make_table(ks), tgt_of(ks)
    if 'ownlut' in OPT:                    # own unary iteration over the 3*2^(K-2) valid addresses only
        with bld.unary_iteration(addr, range(1 << (K - 2), 1 << K)) as it:
            for v, mq in it:
                for j in range(len(tg)):
                    if (table[v] >> j) & 1:
                        bld.cx(mq, tg[j])
    else:
        bld.init_lookup(table=table, address=addr, target=tg)


def unload(ks):
    bld.del_lookup(table=make_table(ks), address=addr, target=tgt_of(ks))
    for k in ks:
        bld.free(R[k]); R[k] = None


def level_ops(k):
    ops = []
    for i in range(NT):
        sh = 20 + F[k + 1] - F[k] - i
        src = R[k + 1]
        if sh >= len(src):
            continue
        if sh >= 0:
            off, tgt = src[sh:], R[k]
        else:
            off, tgt = src, R[k][-sh:]
        if len(tgt) == 0:
            continue
        ops.append((off, tgt, x[i], k))
    return ops


NROWS = 0


def level(k, inverse=False):
    """rows of level k.  With 'split': the rows only touch the low SPLIT[k] bits of R_k plus one borrow qubit
    (P_k < 2^SPLIT[k] so C_lo - P_k fits in two's complement), then the high part takes the borrow once."""
    global NROWS
    ops = level_ops(k)
    NROWS += len(ops)
    if k in SPLIT:
        b = SPLIT[k]
        sign = bld.alloc_qubits(1)[0] if not inverse else BORROW[k]
        BORROW[k] = sign
        lowx = km.array(list(R[k][:b]) + [sign])
        ops2 = []
        for off, tgt, c, lv in ops:
            lo = len(R[k]) - len(tgt)             # tgt = R[k][lo:]
            assert lo < b
            ops2.append((off[:b + 1 - lo], lowx[lo:], c, lv))
        ops = ops2
        if inverse:
            bld.iadd(1, target=R[k][b:], control=sign)
    for off, tgt, c, lv in (reversed(ops) if inverse else ops):
        csub(off, tgt, c, lv, inverse=inverse)
    if k in SPLIT:
        if not inverse:
            bld.isub(1, target=R[k][b:], control=sign)
        else:
            bld.free(sign); BORROW[k] = None


BORROW = {}


# schedule: list of ('load', ks) / ('unload', ks) / ('level', k); the reverse is the mirror image
if 'sep' in OPT and P >= 2:
    SCHED = [('load', [P, P - 1])] + [('level', P - 1), ('unload', [P])]
    for k in range(P - 2, -1, -1):
        SCHED += [('load', [k]), ('level', k)]
else:
    SCHED = [('load', list(range(P, -1, -1)))] + [('level', k) for k in range(P - 1, -1, -1)]


def run(step, inverse):
    kind, arg = step
    bld.info_tag(f'@stage:{"un" if inverse else ""}{kind}{arg}')
    if kind == 'load':
        (unload if inverse else load)(arg)
    elif kind == 'unload':
        (load if inverse else unload)(arg)
    else:
        level(arg, inverse)


for st_ in SCHED:
    run(st_, False)

# ---------- S: denormalise ----------
bld.info_tag('@stage:shift')
ext = bld.alloc_qubits(10)
Y = km.array(list(R[0][:F[0] + 1]) + list(ext))
assert WID[0] == F[0] + 1
W = len(Y)
bld.left_rotate(Y, s)

# ---------- P: phase ----------
bld.info_tag('@stage:phase')
drop = F[0] + 10 - LOWCUT
for q in range(max(drop, 0), W):
    k = F[0] + 10 - q                     # weight 2^-k turns
    if k >= 1:
        bld.z_pow(Y[q], 2.0**(1 - k) if k <= 60 else 0)

# ---------- reverse ----------
bld.info_tag('@stage:unshift')
bld.right_rotate(Y, s)
bld.free(ext)
for st_ in reversed(SCHED):
    run(st_, True)
assert all(r is None for r in R), R
bld.info_tag('@stage:unnorm')
for a, b in reversed(SH):
    bld.right_rotate(x, a, control=s[b])
    zero_flag(a, s[b])
bld.free(s)

circ = bld.finish_circuit()
st = circ.operation_statistics()
print(f'K={K} p={P} F={F[::-1]} widths={WID[::-1]} lowcut={LOWCUT}: Q={circ.num_qubits} '
      f'Toffoli={st.num_toffoli_like} T={st.num_t_like} rot={st.num_z_pow(min_clifford_hierarchy_level=4)} '
      f'ops={len(circ)} horner_rows={NROWS}')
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
