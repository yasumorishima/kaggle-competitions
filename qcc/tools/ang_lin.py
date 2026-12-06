# own code. For ANGLE_k circuit k: simulate the verifier's lanes (addresses 0..A-1; forward pass with word registers
# holding batch k-1 (zero for k=0), reverse pass holding batch k; `rep` random HMR draws each), and replace every CCX
# whose effect on its target equals an affine GF(2) combination of other qubits' (deterministic) values by CX/X gates.
# usage: ang_lin.py in.kmx base.npz k rep out.kmx [fresh]
# (12-04 later) base.npz MUST come from loader_words.py (the words the circuits load). The submission.npz
# 'angle_words' table differs on 1,246 don't-care entries, which caused the 76/4,876-lane disagreement for k>=1.
# The verifier's contract is the default form (forward: batch k-1 -> batch k; reverse: batch k -> batch k-1):
# recover_words_from_circuits writes the batch it just read back into the registers before the next circuit.
# 'fresh' (zero start) is NOT the contract; kept only to reproduce the 12-04 morning log.
import sys, re, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from trace import parse, Tracer
path, base, k, rep, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
FRESH = len(sys.argv) > 6 and sys.argv[6] == 'fresh'
d = np.load(base); words = d['words'].astype(np.int64); brot = int(d['brot'])
A = words.shape[0]; J = 5
lines = open(path).read().split('\n')
regs = {}; names = {}
for ln in lines:
    t = ln.split()
    if t and t[0] == 'APPEND_TO_REGISTER': regs.setdefault(t[2], []).append(int(t[1][1:]))
    elif t and t[0] == 'REGISTER': names[t[2].strip('"')] = t[1]
sel = regs[names['selection']]; wregs = [regs[names[f'word_{j}']] for j in range(J)]
def batch(kk): return np.zeros((A, J), np.int64) if kk < 0 else words[:, J * kk:J * kk + J]
init = np.concatenate([batch(-1 if FRESH else k - 1)] * rep + [batch(k)] * rep)      # lanes: (pass, rep, address)
addr = np.tile(np.arange(A), 2 * rep)
L = len(addr)
ops = parse(path)
nq = 1 + max(int(a[1:]) for o, AA, c in ops for a in AA if a.startswith('q'))
nb = 1 + max([int(a[1:]) for o, AA, c in ops for a in AA if a.startswith('b')] + [c for o, AA, c in ops if c is not None] + [0])
tr = Tracer(np.zeros(L, np.int64), nq, nb, np.random.default_rng(1234 + k))
W = tr.W
def pack(bits): return np.packbits(np.pad(bits.astype(np.uint8), (0, W * 64 - L)), bitorder='little').view(np.uint64)
tr.q[:] = 0
for i, qq in enumerate(sel): tr.q[qq] = pack((addr >> i) & 1)
for j in range(J):
    for i, qq in enumerate(wregs[j]): tr.q[qq] = pack((init[:, j] >> i) & 1)
def toint(v): return int.from_bytes(v.tobytes(), 'little')
groups = [(p, r) for p in range(2) for r in range(rep)]
def det(x):   # same value across the rep draws of each pass
    chunks = [(x >> ((p * rep + r) * A)) & ((1 << A) - 1) for p, r in groups]
    return all(chunks[p * rep + r] == chunks[p * rep] for p, r in groups)
FULL = (1 << L) - 1
# map parsed op index -> line number in the text
opline = [n for n, ln in enumerate(lines) if ln.split() and ln.split()[0] not in ('APPEND_TO_REGISTER', 'REGISTER')]
repl = {}
UNC = []; COMP = []; OTH = []
for i, (op, AA, c) in enumerate(ops):
    if op == 'CCX':
        m = toint(tr.mask(c))
        if m:
            a, b, t = (int(s[1:]) for s in AA)
            qa, qb = toint(tr.q[a]), toint(tr.q[b])
            delta = qa & qb & m
            qt = toint(tr.q[t])
            if (qt & m) == delta and delta: UNC.append((i, c))
            elif (qt & m) == 0: COMP.append(i)
            else: OTH.append(i)
            if det(qa) and det(qb):
                # basis: constant (on mask lanes) and deterministic other qubits, restricted to mask lanes
                piv = {}   # pivot bit -> (vector, combo set)
                def reduce(v, combo):
                    while v:
                        hb = v.bit_length() - 1
                        if hb not in piv: return v, combo, hb
                        pv, pc = piv[hb]; v ^= pv; combo = combo ^ pc
                    return 0, combo, None
                cand = [('one', m)] + [(qq, toint(tr.q[qq]) & m) for qq in range(nq) if qq != t]
                for nm, vec in cand:
                    if not vec or (nm != 'one' and not det(toint(tr.q[nm]))): continue
                    v, combo, hb = reduce(vec, frozenset([nm]))
                    if v: piv[hb] = (v, combo)
                v, combo, _ = reduce(delta, frozenset())
                if v == 0:
                    repl[i] = sorted(combo, key=lambda z: (z != 'one', z if z == 'one' else int(z)))
    tr.step(op, AA, c)
out = []
for n, ln in enumerate(lines):
    out.append(ln)
idx = {opline[i]: i for i in repl}
new = []
for n, ln in enumerate(lines):
    if n in idx:
        t = ln.split(); cond = ''
        if 'if' in t: cond = ' if ' + t[t.index('if') + 1]
        tgt = t[3]
        for z in repl[idx[n]]:
            new.append(f'X {tgt}{cond}' if z == 'one' else f'CX q{z} {tgt}{cond}')
    else:
        new.append(ln)
open(outp, 'w').write('\n'.join(new))
print('uncompute', len(UNC), UNC[:5], 'compute', len(COMP), 'other', len(OTH))
print(path, 'k', k, 'CCX replaced', len(repl), [len(v) for v in repl.values()])
# sanity: final word registers = batch k (forward lanes) / batch k-1 (reverse lanes)
exp = np.concatenate([batch(k)] * rep + [batch(-1 if FRESH else k - 1)] * rep)
U = lambda v: np.unpackbits(v.view(np.uint8), bitorder='little')[:L].astype(np.int64)
got = np.stack([sum(U(tr.q[qq]) << i for i, qq in enumerate(wregs[j])) for j in range(J)], 1)
print('sim words ok', bool((got == exp).all()))
if not (got == exp).all(): sys.exit('sim words mismatch: rebuild base.npz with loader_words.py (the result above is not valid)')
