# own code (12-04, kaggle-notes #23): exact AND-XOR audit of one ANGLE_k loader on the verifier's lanes.
# Lanes: every address on the forward pass (word registers = batch k-1, zero for k=0) and on the reverse pass
# (= batch k); values are GF(2) lane vectors (Python ints). The loader is a 2-level XAG:
#   L1: CCX into a zero ancilla (products of address / word bits / earlier L1), uncomputed by HMR + CZ fix-ups;
#   L2: CCX into a word bit (product of two L1-feature combinations), spread by CX fans.
# Checks (each is a sufficient way to save >= 1 Toffoli; all were 0 on the 12-04 frontier bundle):
#   1 global redundancy: AND j can go if every later AND input and every output stays in the span without it;
#   2 output columns: two L2 terms with equal output columns (2->1), triples with c_i+c_j+c_l=0 (count only);
#   3 don't-care slack: an L2 product removable when outputs only need to match on care words and the delta
#     stays pass-invariant (left null space of the projected feature/product matrix).
# usage: python3 -I loader_xag.py <angle_k.kmx> <base.npz from loader_words.py> <k>
import sys, itertools, collections, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from trace import parse
path, base, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
B = np.load(base); words = B['words'].astype(np.int64); A = words.shape[0]; J = 5; brot = int(B['brot'])
lines = open(path).read().split('\n'); regs = {}; names = {}
for ln in lines:
    t = ln.split()
    if t and t[0] == 'APPEND_TO_REGISTER': regs.setdefault(t[2], []).append(int(t[1][1:]))
    elif t and t[0] == 'REGISTER': names[t[2].strip('"')] = t[1]
sel = regs[names['selection']]; wregs = [regs[names[f'word_{j}']] for j in range(J)]
wq = {qq for w in wregs for qq in w}
def batch(kk): return np.zeros((A, J), np.int64) if kk < 0 else words[:, J * kk:J * kk + J]
init = np.concatenate([batch(k - 1), batch(k)]); addr = np.tile(np.arange(A), 2); L = 2 * A; FULL = (1 << L) - 1
def vec(bits): return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder='little').tobytes(), 'little')
def bitsof(v): return np.unpackbits(np.frombuffer(v.to_bytes((L + 7) // 8, 'little'), np.uint8), bitorder='little')[:L]
ops = parse(path)
nq = 1 + max(int(a[1:]) for o, AA, c in ops for a in AA if a.startswith('q'))
q = [0] * nq
for i, qq in enumerate(sel): q[qq] = vec((addr >> i) & 1)
for j in range(J):
    for i, qq in enumerate(wregs[j]): q[qq] = vec((init[:, j] >> i) & 1)
basis0 = [FULL] + [q[qq] for qq in sel] + [q[qq] for w in wregs for qq in w]
ands = []   # (a, b, g, is_L1)
for op, AA, c in ops:
    if op == 'CX': x, y = (int(s[1:]) for s in AA); q[y] ^= q[x]
    elif op == 'X': q[int(AA[0][1:])] ^= FULL
    elif op == 'CCX':
        x, y, t = (int(s[1:]) for s in AA); g = q[x] & q[y]
        ands.append((q[x], q[y], g, q[t] == 0 and t not in wq)); q[t] ^= g
    elif op == 'HMR': q[int(AA[0][1:])] = 0
    elif op in ('CZ', 'Z'): pass
    else: raise ValueError(op)
outs = [q[qq] for w in wregs for qq in w]
exp = np.concatenate([batch(k), batch(k - 1)])
ok = all(outs[j * brot + i] == vec((exp[:, j] >> i) & 1) for j in range(J) for i in range(brot))
clean = all(q[qq] == 0 for qq in range(nq) if qq not in wq and qq not in sel)
l1 = [i for i, a in enumerate(ands) if a[3]]; l2 = [i for i, a in enumerate(ands) if not a[3]]
print(f'k {k}: ANDs {len(ands)} (L1 {len(l1)}, L2 {len(l2)}), words match on all {L} lanes: {ok}, workspace clean: {clean}')
if not ok: sys.exit('simulator/words mismatch: rebuild base.npz with loader_words.py')
class Span:
    def __init__(self): self.piv = {}
    def red(self, v, c=0, track=False):
        while v:
            h = v.bit_length() - 1; p = self.piv.get(h)
            if p is None: break
            v ^= p[0]; c ^= p[1]
        return (v, c) if track else v
    def add(self, v, tag=0):
        v, c = self.red(v, tag, True)
        if v: self.piv[v.bit_length() - 1] = (v, c)
        return v != 0
    def has(self, v): return self.red(v) == 0
    def copy(self): s = Span(); s.piv = dict(self.piv); return s
# 1 global redundancy
pre = [Span()]; [pre[0].add(v) for v in basis0]
for a, b, g, _ in ands: s = pre[-1].copy(); s.add(g); pre.append(s)
red = []
for j in range(len(ands)):
    s = pre[j].copy(); good = True
    for a, b, g, _ in ands[j + 1:]:
        if not (s.has(a) and s.has(b)): good = False; break
        s.add(g)
    if good and all(s.has(o) for o in outs): red.append(j)
print('1 globally redundant ANDs:', red)
# 2 output columns of the L2 terms (coefficients of each L2 product in the 35 outputs, modulo the L1 features)
S = Span(); elems = basis0 + [ands[i][2] for i in l1] + [ands[i][2] for i in l2]; nF = len(basis0) + len(l1)
for idx, e in enumerate(elems): assert S.add(e, 1 << idx), 'dependent'
C = [0] * len(l2)
for o, ov in enumerate(outs):
    r, c = S.red(ov, 0, True); assert r == 0
    for t in range(len(l2)):
        if c >> (nF + t) & 1: C[t] |= 1 << o
cnt = collections.Counter(C); Sx = set(C)
tri = sum(1 for x, y in itertools.combinations(C, 2) if x ^ y in Sx) // 3
print(f'2 L2 columns: zero {cnt.get(0, 0)}, duplicate {sum(v - 1 for v in cnt.values() if v > 1)} (2->1 merges), '
      f'triples c_i+c_j+c_l=0: {tri} (3->2 candidates, need a product search)')
# 3 don't-care slack (L2 product removable on care words with a pass-invariant delta)
if 'care' in B.files:
    care = B['care'][:, J * k:J * k + J]
    hi = [1 + len(sel) + brot * j + b for j in range(J) for b in (brot - 2, brot - 1)]
    G = [basis0[0]] + basis0[1:1 + len(sel)] + [basis0[h] for h in hi] + [ands[i][2] for i in l1]
    nG0 = len(G); G = np.array([bitsof(v) for v in G + [ands[i][2] for i in l2]])
    fw, rv = G[:, :A], G[:, A:]; rem = {}
    for j in range(J):
        M = np.concatenate([fw[:, care[:, j]], fw ^ rv], 1)
        Mi = [vec(r) for r in M]; s = Span(); null = []
        for idx, v in enumerate(Mi):
            r, c = s.red(v, 1 << idx, True)
            if r: s.piv[r.bit_length() - 1] = (r, c)
            else: null.append(c)
        rem[j] = {t for t in range(len(l2)) if any(c >> (nG0 + t) & 1 for c in null)}
    out = [t for t in range(len(l2)) if all(t in rem[o // brot] for o in range(35) if C[t] >> o & 1)]
    print(f'3 care words per batch word {care.sum(0).tolist()}; removable L2 products: {out}')
# 4 (optional, argv[4] == 'tri'): 3->2 product search on each triple c_i+c_j+c_l=0. The outputs then need only the
# 2-dim space {P_i+P_l, P_j+P_l} modulo V' = span(features, other products); a merge exists if two of the three
# sums equal one product (u.F)(v.F) modulo V'. For a fixed first factor m = u.F the condition is linear in v, so
# we try every u in a pool (u, v, u+v of all L2 terms and L1 inputs, single features) and solve for v.
if len(sys.argv) > 4 and sys.argv[4] == 'tri':
    import time
    Fv = elems[:nF]; P = [ands[i][2] for i in l2]
    def coef(v): r, c = S.red(v, 0, True); assert r == 0 and c >> nF == 0; return c & ~1
    pool = set()
    for i in l2 + l1:
        a, b = coef(ands[i][0]), coef(ands[i][1]); pool |= {a, b, a ^ b}
    pool |= {1 << j for j in range(1, nF)}; pool.discard(0)
    def lin(c):
        v = 0
        for j in range(nF):
            if c >> j & 1: v ^= Fv[j]
        return v
    ML = [lin(c) for c in sorted(pool)]
    idx = {c: t for t, c in enumerate(C)}
    trip = sorted({tuple(sorted((x, y, idx[C[x] ^ C[y]]))) for x, y in itertools.combinations(range(len(C)), 2) if C[x] ^ C[y] in idx})
    t0 = time.time(); found = []
    for (i, j, l) in trip:
        base = Span(); [base.add(v) for v in Fv]; [base.add(P[t]) for t in range(len(P)) if t not in (i, j, l)]
        tg = {'il': P[i] ^ P[l], 'jl': P[j] ^ P[l], 'ij': P[i] ^ P[j]}; hits = {}
        for m in ML:
            s = base.copy()
            for f in Fv: s.add(m & f)
            for nm, v in tg.items():
                if nm not in hits and s.has(v): hits[nm] = m
            if len(hits) >= 2: break
        if len(hits) >= 2: found.append((i, j, l, sorted(hits)))
    print(f'4 triples {len(trip)}, factor pool {len(ML)}, 3->2 merges found {found} ({time.time() - t0:.0f} s)')
