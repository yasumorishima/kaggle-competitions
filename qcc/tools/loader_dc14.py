# own code (12-09, kaggle-notes #23): 3->2 merges of L2 products in the LAST chemistry loader (k = 14) when the
# don't-care words of batch 14 are left free. Batch 14 is read by loader 14 only (no later loader), so a don't-care word
# there (rotation on a zero parent and child, hosts' Givens order, base.npz['care'] from loader_words.py) can take any
# value as long as the loaded delta stays pass-invariant (forward lane value = reverse lane value) and the features the
# loader reads stay unchanged. Lane model and simulator as in loader_xag.py.
# Test (lenient first filter, a necessary condition): quotient every lane vector by N = span(e_fw(a) + e_rv(a)) over the
# don't-care addresses a of batch 14 (any word), then run the 12-04 triple search (c_i + c_j + c_l = 0 output columns;
# a merge needs two of P_i+P_l, P_j+P_l, P_i+P_j to equal m*u modulo span(features, other products)) with a larger
# first-factor pool. If nothing passes even this lenient test, the component is 0.
# usage: python3 -I loader_dc14.py <angle_k_14.kmx> <base.npz> [k=14] [n_random_m]
import sys, itertools, collections, time, random, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from trace import parse
path, base = sys.argv[1], sys.argv[2]; k = int(sys.argv[3]) if len(sys.argv) > 3 else 14
nrand = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
B = np.load(base); words = B['words'].astype(np.int64); A = words.shape[0]; J = 5; brot = int(B['brot'])
care = B['care']
regs = {}; names = {}
for ln in open(path):
    t = ln.split()
    if t and t[0] == 'APPEND_TO_REGISTER': regs.setdefault(t[2], []).append(int(t[1][1:]))
    elif t and t[0] == 'REGISTER': names[t[2].strip('"')] = t[1]
sel = regs[names['selection']]; wregs = [regs[names[f'word_{j}']] for j in range(J)]
wq = {qq for w in wregs for qq in w}
def batch(kk): return np.zeros((A, J), np.int64) if kk < 0 else words[:, J * kk:J * kk + J]
init = np.concatenate([batch(k - 1), batch(k)]); addr = np.tile(np.arange(A), 2); L = 2 * A; FULL = (1 << L) - 1
def vec(bits): return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder='little').tobytes(), 'little')
ops = parse(path)
nq = 1 + max(int(a[1:]) for o, AA, c in ops for a in AA if a.startswith('q'))
q = [0] * nq
for i, qq in enumerate(sel): q[qq] = vec((addr >> i) & 1)
for j in range(J):
    for i, qq in enumerate(wregs[j]): q[qq] = vec((init[:, j] >> i) & 1)
basis0 = [FULL] + [q[qq] for qq in sel] + [q[qq] for w in wregs for qq in w]
ands = []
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
l1 = [i for i, a in enumerate(ands) if a[3]]; l2 = [i for i, a in enumerate(ands) if not a[3]]
print(f'k {k}: ANDs {len(ands)} (L1 {len(l1)}, L2 {len(l2)}), words match: {ok}', flush=True)
assert ok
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
    def dim(self): return len(self.piv)
    def fred(self, v, c=0):
        # canonical (linear) reduction: clear every pivot bit, not only the leading ones
        for h in sorted(self.piv, reverse=True):
            if v >> h & 1:
                p = self.piv[h]; v ^= p[0]; c ^= p[1]
        return v, c
S = Span(); elems = basis0 + [ands[i][2] for i in l1] + [ands[i][2] for i in l2]; nF = len(basis0) + len(l1)
for idx, e in enumerate(elems): assert S.add(e, 1 << idx), 'dependent'
def coef(v): r, c = S.red(v, 0, True); assert r == 0; return c
# which word bits does the loader read (AND factors, output linear parts)? b5^b6 gauge features are fine.
wb0 = 1 + len(sel)
used = collections.Counter()
for a, b, g, _ in ands:
    for f in (a, b):
        c = coef(f)
        for t in range(35):
            if c >> (wb0 + t) & 1: used[('factor', t)] += 1
C = [0] * len(l2)
for o, ov in enumerate(outs):
    c = coef(ov)
    for t in range(35):
        if c >> (wb0 + t) & 1 and t != o: used[('out', o, t)] += 1
    for t in range(len(l2)):
        if c >> (nF + t) & 1: C[t] |= 1 << o
print('word bits read (word*7+bit):', sorted(set(x[1] if x[0] == 'factor' else x[2] for x in used)), flush=True)
# batch-k don't-care addresses (any word) -> quotient pi
if k == 14:
    dcmask = ~care[:, J * k:J * k + J]
else:  # only the words don't-care in every later batch (suffix) are free for loader k alone
    dcmask = np.ones((A, J), bool)
    for kk in range(k, 15): dcmask &= ~care[:, J * kk:J * kk + J]
dca = np.where(dcmask.any(1))[0]
print(f'free (pass-invariant) addresses for loader {k}: {len(dca)}; free words {int(dcmask.sum())}', flush=True)
fwm = vec(np.isin(np.arange(L), dca)); rvm = fwm << A
def pi(v):
    r = (v & rvm) >> A
    return (v ^ r) & ~rvm
Fv = [pi(v) for v in elems[:nF]]; P = [pi(ands[i][2]) for i in l2]; Fraw = elems[:nF]
SF = Span(); [SF.add(v) for v in Fv]
print(f'dim pi(F) {SF.dim()} of {nF}; dim pi(F+P) ', end='')
s2 = SF.copy(); [s2.add(p) for p in P]; print(s2.dim(), 'of', nF + len(P), flush=True)
# first-factor pool: factors of every AND and their sums, single features, random sparse sums
pool = set()
for i in l2 + l1:
    a, b = coef(ands[i][0]) & ((1 << nF) - 1), coef(ands[i][1]) & ((1 << nF) - 1); pool |= {a, b, a ^ b}
pool |= {1 << j for j in range(1, nF)}
rng = random.Random(k)
plist = sorted(pool)
for _ in range(nrand):
    x = rng.choice(plist) ^ rng.choice(plist)
    if rng.random() < .5: x ^= 1 << rng.randrange(1, nF)
    pool.add(x)
pool.discard(0); pool = {c & ~1 for c in pool}; pool.discard(0)
def lin(c):
    v = 0
    for j in range(nF):
        if c >> j & 1: v ^= Fraw[j]
    return v
ML = [lin(c) for c in sorted(pool)]
idx = {c: t for t, c in enumerate(C)}
trip = sorted({tuple(sorted((x, y, idx[C[x] ^ C[y]]))) for x, y in itertools.combinations(range(len(C)), 2) if C[x] ^ C[y] in idx})
print(f'triples {len(trip)}, first-factor pool {len(ML)}', flush=True)
# self-test: a single product P_i must be found with its own first factor
if trip:
    i0 = trip[0][0]; bs = SF.copy(); [bs.add(P[t]) for t in range(len(P)) if t != i0]
    s = bs.copy(); m0 = ands[l2[i0]][0]
    for f in Fraw: s.add(pi(m0 & f))
    assert s.has(P[i0]), 'self-test failed'; print('self-test ok', flush=True)
t0 = time.time(); found = []; best = collections.Counter()
for n, (i, j, l) in enumerate(trip if not (len(sys.argv) > 5) else []):
    bs = SF.copy(); [bs.add(P[t]) for t in range(len(P)) if t not in (i, j, l)]
    tg = {'il': P[i] ^ P[l], 'jl': P[j] ^ P[l], 'ij': P[i] ^ P[j]}; hits = {}
    for m in ML:
        s = bs.copy()
        for f in Fraw: s.add(pi(m & f))
        for nm, v in tg.items():
            if nm not in hits and s.has(v): hits[nm] = m
        if len(hits) >= 2: break
    best[len(hits)] += 1
    if len(hits) >= 2: found.append((i, j, l, sorted(hits)))
    if n % 5 == 4: print(f'  {n + 1}/{len(trip)} triples, {time.time() - t0:.0f} s, hits so far {dict(best)}', flush=True)
print(f'RESULT k {k}: triples {len(trip)}, pool {len(ML)}, triples by number of targets hit {dict(best)}, 3->2 merges {found} ({time.time() - t0:.0f} s)')
# 2nd measure (any exchange, not only triples): for each first factor m, the number of products m*u that fall inside
# span(F, P) (intersection dim), with and without the don't-care quotient. Equal counts = the free words add nothing.
if len(sys.argv) > 5 and sys.argv[5] == 'inter':
    full_r = Span(); [full_r.add(v) for v in Fv + P]
    full_u = Span(); [full_u.add(v) for v in Fraw + [ands[i][2] for i in l2]]
    tot = collections.Counter(); t0 = time.time()
    for n, m in enumerate(ML):
        rel = []; unr = []
        for sp, fn, out in ((full_r, pi, rel), (full_u, lambda v: v, unr)):
            s = sp.copy(); mf = Span(); base_dim = s.dim()
            for f in Fraw:
                v = fn(m & f); mf.add(v); s.add(v)
            # intersection dim = dim(mF) + dim(FP) - dim(sum); dim(mF) includes the part already inside F
            out.append(mf.dim() + base_dim - s.dim())
        tot[(rel[0], unr[0])] += 1
    print(f'INTER k {k}: (relaxed, unrelaxed) intersection dims over {len(ML)} first factors: {sorted(tot.items())} ({time.time() - t0:.0f} s)')
# 3rd test (12-09, general exchange): Y_m = P-coordinate vectors y of every product m*u inside span(F, P) (quotient pi when
# relaxed). A set D of products whose output columns are minimally dependent (sum 0) can be replaced by |D|-1 new products
# iff the even-weight D-projections of the achievable y's span the (|D|-1)-dim even space (loader_exch.py criterion).
# D of size 3..6 enumerated by xor hashing of the output columns.
if len(sys.argv) > 5 and sys.argv[5] == 'exch':
    r = len(P)
    def ybases(fn):
        sp = Span()
        for t, v in enumerate([fn(x) for x in Fraw]): sp.add(v, 0)
        for t, v in enumerate([fn(ands[i][2]) for i in l2]): assert sp.add(v, 1 << t)
        out = []
        for m in ML:
            sec = Span(); Ys = Span(); ys = []
            for t, f in enumerate(Fraw):
                v, c = sp.fred(fn(m & f), 0)
                v, c2 = sec.red(v, c << 0 | (1 << (r + t)), True)
                if v: sec.piv[v.bit_length() - 1] = (v, c2)
                else:
                    y = c2 & ((1 << r) - 1)
                    if y and Ys.add(y): ys.append(y)
            out.append(ys)
        return out
    t0 = time.time()
    YR = ybases(pi); YU = ybases(lambda v: v)
    print(f'Y bases: relaxed total dim {sum(map(len, YR))}, unrelaxed {sum(map(len, YU))} ({time.time() - t0:.0f} s)', flush=True)
    # minimal dependent sets of output columns
    Ds = set()
    pairs = collections.defaultdict(list)
    for a, b in itertools.combinations(range(r), 2): pairs[C[a] ^ C[b]].append((a, b))
    for a in range(r):                                   # size 3
        for (b, c) in pairs.get(C[a], []):
            if a not in (b, c): Ds.add(tuple(sorted((a, b, c))))
    for v, lst in pairs.items():                         # size 4
        for (a, b), (c, d) in itertools.combinations(lst, 2):
            if len({a, b, c, d}) == 4: Ds.add(tuple(sorted((a, b, c, d))))
    trip = collections.defaultdict(list)
    for a, b, c in itertools.combinations(range(r), 3): trip[C[a] ^ C[b] ^ C[c]].append((a, b, c))
    for a in range(r):                                   # size 5 (pair + triple) and 6 (triple + triple)
        pass
    for v, lst in pairs.items():
        for (a, b) in lst:
            for (c, d, e) in trip.get(v, []):
                s5 = {a, b, c, d, e}
                if len(s5) == 5: Ds.add(tuple(sorted(s5)))
    n6 = 0
    for v, lst in trip.items():
        if len(lst) > 1:
            for x, y in itertools.combinations(lst, 2):
                s6 = set(x) | set(y)
                if len(s6) == 6: Ds.add(tuple(sorted(s6))); n6 += 1
    def rank(vs):
        s = Span(); return sum(s.add(v) for v in vs)
    Dmin = [D for D in Ds if rank([C[i] for i in D]) == len(D) - 1]
    print(f'minimally dependent D by size: {sorted(collections.Counter(map(len, Dmin)).items())}', flush=True)
    def proj(y, D):
        p = 0
        for t, i in enumerate(D):
            if y >> i & 1: p |= 1 << t
        return p
    def evendim(Yb, D):
        acc = Span()
        for ys in Yb:
            ps = Span(); pv = []
            for y in ys:
                p = proj(y, D)
                if ps.add(p): pv.append(p)
            odd = [p for p in pv if bin(p).count('1') & 1]
            ev = [p for p in pv if not bin(p).count('1') & 1]
            if odd: ev += [p ^ odd[0] for p in odd[1:]]
            for p in ev: acc.add(p)
        return acc.dim()
    res = collections.Counter(); gains = []
    for D in Dmin:
        dr, du = evendim(YR, D), evendim(YU, D)
        res[(len(D), len(D) - 1 - dr, len(D) - 1 - du)] += 1
        if dr == len(D) - 1: gains.append((D, du == len(D) - 1))
    print('EXCH (|D|, missing dims relaxed, missing dims unrelaxed): count ->', sorted(res.items()))
    print(f'EXCH gains (D, also without relaxation): {gains[:20]} total {len(gains)} ({time.time() - t0:.0f} s)')
