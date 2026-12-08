# Can the unconditional T (Z_POW 1.75 at a given line) be folded into an existing arbitrary rotation acting on the same Boolean value?
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); import trace as T
kmx = sys.argv[2]; LT = int(sys.argv[3])
lines = open(kmx).read().split('\n'); lnum = []
for i, ln in enumerate(lines, 1):
    t = ln.split()
    if not t or t[0] in ('APPEND_TO_REGISTER','REGISTER'): continue
    lnum.append(i)
ops = T.parse(kmx)
rng = np.random.default_rng(3)
xs = np.unique(np.concatenate([np.arange(1, 8193), rng.integers(1, T.MAXX+1, 100000)])).astype(np.int64); n = len(xs)
tr = T.Tracer(xs, 36, 3000, rng)
bits = lambda v: np.unpackbits(v.view(np.uint8), bitorder='little')[:n]
vals = []; vT = None
allv = {}  # snapshot every qubit at every op: too big; instead compare against vT online after it is known (two passes)
for j, (op, a, c) in enumerate(ops):
    if op == 'Z_POW':
        q = int(a[0][1:]); v = bits(tr.q[q] & tr.mask(c)); vals.append((lnum[j], q, a[1][:12], c, v))
    tr.step(op, a, c)
vT = [v for L, q, ang, c, v in vals if L == LT][0]
for L, q, ang, c, v in vals:
    if L == LT: continue
    d = (v ^ vT).mean()
    print(L, 'q%d' % q, ang, 'cond' if c is not None else '', 'diff %.4f' % d, '<-- EQUAL' if d == 0 else ('<-- COMPLEMENT' if d == 1 else ''))
# second pass: does vT appear as the value of ANY qubit at ANY time (for a later/earlier rotation insertion point)?
tr = T.Tracer(xs, 36, 3000, np.random.default_rng(3))
hits = 0
for j, (op, a, c) in enumerate(ops):
    if j % 5 == 0:
        for q in range(36):
            v = bits(tr.q[q])
            if (v == vT).all() or (v != vT).all(): hits += 1; 
    tr.step(op, a, c)
print('qubit-time slots holding vT or its complement (sampled every 5 ops):', hits)
