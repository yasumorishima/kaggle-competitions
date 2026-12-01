# classify every CCX/CSWAP/CCZ of an invsqrt kmx over sampled x: compute (target 0 before), uncompute (target == a&b
# before, i.e. 0 after), constant control (a or b constant over all lanes -> CX/no-op), and executed fraction.
import sys, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from trace import parse, Tracer
path = sys.argv[1]; n = int(sys.argv[2])
ops = parse(path)
nq = 1 + max(int(a[1:]) for o, A, c in ops for a in A if a.startswith('q'))
nb = 1 + max([int(a[1:]) for o, A, c in ops for a in A if a.startswith('b')] + [c for o, A, c in ops if c is not None] + [0])
rng = np.random.default_rng(5)
xs = np.unique(np.concatenate([rng.integers(1, 3133453, n), np.arange(1, 4097), np.arange(3133452 - 4096, 3133453)])).astype(np.int64)
tr = Tracer(xs, nq, nb, np.random.default_rng(11))
cnt = {}; ex = []
def pc(v, m): return int(sum(int(x).bit_count() for x in (v & m)))
for i, (op, A, c) in enumerate(ops):
    if op in ('CCX', 'CCZ', 'CSWAP'):
        m = tr.mask(c); tot = pc(tr.full, tr.full); ne = pc(m, tr.full)
        if ne == 0: kind = 'never'
        else:
            q = [tr.q[int(a[1:])] for a in A]
            if op == 'CCX':
                a, b, t = q
                const = lambda v: pc(v, m) in (0, ne)
                if const(a) or const(b): kind = 'constctl'
                elif pc(a & b, m) == 0: kind = 'andzero'
                elif pc((a & b) ^ a, m) == 0 or pc((a & b) ^ b, m) == 0: kind = 'andlinear'
                elif pc(t, m) == 0: kind = 'compute'
                elif pc(t ^ (a & b), m) == 0: kind = 'uncompute'
                else: kind = 'other'
            elif op == 'CSWAP':
                cc, u, v2 = q
                if pc(cc, m) in (0, ne): kind = 'cswap_const'
                elif pc(u ^ v2, m) == 0: kind = 'cswap_eq'
                elif pc(cc & (u ^ v2), m) == 0: kind = 'cswap_noop'
                else: kind = 'CSWAP'
            else: kind = op
        cnt[kind] = cnt.get(kind, 0) + 1
        if kind not in ('compute', 'other', 'CSWAP', 'CCZ', 'never'): ex.append((i, op, A, c, kind, ne / tot))
    tr.step(op, A, c)
print(cnt)
for e in ex[:40]: print(e)
print('uncompute executed-weighted', sum(e[5] for e in ex if e[4] == 'uncompute'), 'constctl weighted', sum(e[5] for e in ex if e[4] == 'constctl'))
