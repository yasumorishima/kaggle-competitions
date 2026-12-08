# Snapshot all 36 invsqrt qubits every <step> lines in [lo,hi] (+ the HMR line 24563 of the b2124 phase repair). 12-08.
import sys, numpy as np, pickle
sys.path.insert(0, sys.argv[1]); import trace as T
ops = T.parse(sys.argv[2])
lines = open(sys.argv[2]).read().split('\n')
idx = {}; k = 0
for i, ln in enumerate(lines, 1):
    t = ln.split()
    if not t or t[0] in ('APPEND_TO_REGISTER','REGISTER'): continue
    idx[i] = k; k += 1
lo, hi, step = (int(x) for x in sys.argv[3].split(','))
want = set(range(lo, hi+1, step)) | {24563}
rng = np.random.default_rng(1)
xs = np.unique(np.concatenate([np.arange(1, 4097), rng.integers(1, T.MAXX+1, 60000)])).astype(np.int64)
n=len(xs)
tr = T.Tracer(xs, 36, 3000, rng)
def bits(v): return np.unpackbits(v.view(np.uint8), bitorder='little')[:n]
out = {}; inv = {idx[w]: w for w in want if w in idx}
for j, (op, a, c) in enumerate(ops):
    if j in inv:
        out[inv[j]] = np.array([bits(tr.q[i]) for i in range(36)], np.uint8)
        if inv[j]==24563: mask=bits(tr.mask(None)); bmask = bits(tr.b[2124])
    tr.step(op, a, c)
    if j in inv and inv[j]==24563: bm = bits(tr.b[2124])
pickle.dump((out, bm), open(sys.argv[4], 'wb'))
print(len(out))
