"""(own, invsqrt I-own v2) Circuit of the centred signed-digit Horner of inv_own_pm.py (100% our code; kickmix
primitives iadd/isub, lookup, unary iteration, rotations, multi_controlled_x are used as parts).

Differences against inv_own_build.py (v1):
  pm     every Horner row is "if t_i: R -= A else R += A" = CX(t_i -> R); R += A; CX(t_i -> R): a plain adder
         instead of a controlled one (the controlled adder costs ~ +24 Toffoli per row).
  split  (always on) level k rows touch only lo = the low b_k bits of R_k plus one carry qubit vb; the lookup loads
         lo+vb with L = C_k mod 2^b (+2^b if needed) so that L + S stays in [0, 2^(b+1)) for every signed row sum S,
         and hi with (C_k - L) >> b; after the rows hi += vb.
  nshift normalisation by a controlled shift (22-a CSWAPs, the top a bits are known 0) instead of a rotation (22).
  qmax=N kickmix builder qubit limit (the library then trades workspace for Toffolis).
Best measured (12-24): K=9 p=2 F=8 20 29 lowcut 38 'nshift': organiser's verifier PASS on every x x 2 shots,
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

bld = km.CircuitBuilder()
for o in OPT:
    if o.startswith('qmax='):
        bld.set_max_qubits(int(o[5:]))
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
        lo = bld.alloc_qubits(b); vb = bld.alloc_qubits(1)[0]; hi = bld.alloc_qubits(WID[k] - b)
        REG[k] = dict(lo=lo, vb=vb, hi=hi)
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
        ops.append((off, tgt, x[i]))
    NROWS += len(ops)
    if inverse:
        bld.isub(1, target=r['hi'], control=r['vb'])
    for off, tgt, c in (reversed(ops) if inverse else ops):
        for q in tgt: bld.cx(c, q)
        (bld.isub if inverse else bld.iadd)(off, target=tgt)
        for q in tgt: bld.cx(c, q)
    if not inverse:
        bld.iadd(1, target=r['hi'], control=r['vb'])


bld.info_tag('@stage:load')
load()
for k in range(P - 1, -1, -1):
    bld.info_tag(f'@stage:level{k}'); level(k)

bld.info_tag('@stage:shift')
ext = bld.alloc_qubits(10)
Y = km.array(list(num(0)[:F[0] + 1]) + list(ext))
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
bld.free(ext)
for k in range(P):
    bld.info_tag(f'@stage:unlevel{k}'); level(k, inverse=True)
bld.info_tag('@stage:unload')
unload()
bld.info_tag('@stage:unnorm')
for a, b in reversed(SH):
    if 'nshift' in OPT: cshift(a, s[b], inverse=True)
    else: bld.right_rotate(x, a, control=s[b])
    zero_flag(a, s[b])
bld.free(s)

circ = bld.finish_circuit()
st = circ.operation_statistics()
print(f'v2 K={K} p={P} F={F[::-1]} widths={[WID[k] for k in range(P, -1, -1)]} split={[SPL[k][0] for k in range(P-1,-1,-1)]}'
      f' lowcut={LOWCUT} opts={sorted(OPT)}: Q={circ.num_qubits} Toffoli={st.num_toffoli_like} T={st.num_t_like}'
      f' rot={st.num_z_pow(min_clifford_hierarchy_level=4)} rows={NROWS}')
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
