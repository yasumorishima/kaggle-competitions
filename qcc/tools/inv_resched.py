"""Reorder commuting operations of an invsqrt kmx to lower the peak number of live qubits (own code, 12-09).
Ops that share no qubit and no classical bit commute exactly (measurements included), so any topological order of the
conflict DAG is the same channel; Toffoli count is unchanged. Liveness of a qubit after its k-th op is taken from a
classical trace over all x (a qubit is live if nonzero in some lane).
usage: inv_resched.py in.kmx out.kmx   (prints peak before/after; the renaming to fewer qubits is inv_rename.py)"""
import sys, heapq, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from trace import parse, Tracer, MAXX

def flatten(path):
    """kmx lines -> header lines, list of (op, args, conds tuple) with PUSH/POP folded into per-op conditions."""
    head, body, stack = [], [], []
    for ln in open(path):
        t = ln.split()
        if not t: continue
        if t[0] in ('APPEND_TO_REGISTER', 'REGISTER'): head.append(ln.rstrip('\n')); continue
        cond = None
        if 'if' in t:
            i = t.index('if'); cond = int(t[i + 1][1:]); t = t[:i]
        if t[0] == 'PUSH_CONDITION': stack.append(cond); continue
        if t[0] == 'POP_CONDITION': stack.pop(); continue
        cs = tuple(c for c in stack if c is not None) + ((cond,) if cond is not None else ())
        body.append((t[0], t[1:], cs))
    return head, body

def emit(head, body, path):
    out = list(head)
    for op, A, cs in body:
        s = ' '.join([op] + list(A))
        if not cs: out.append(s)
        elif len(cs) == 1: out.append(s + f' if b{cs[0]}')
        else:
            for c in cs[:-1]: out.append(f'PUSH_CONDITION if b{c}')
            out.append(s + f' if b{cs[-1]}')
            out += ['POP_CONDITION'] * (len(cs) - 1)
    open(path, 'w').write('\n'.join(out) + '\n')

def to_ops(body):
    """flattened body -> trace ops (PUSH/POP re-expanded) for the Tracer."""
    ops = []
    for op, A, cs in body:
        if len(cs) <= 1: ops.append((op, A, cs[0] if cs else None))
        else:
            for c in cs[:-1]: ops.append(('PUSH_CONDITION', [], c))
            ops.append((op, A, cs[-1])); ops += [('POP_CONDITION', [], None)] * (len(cs) - 1)
    return ops

def qubits(A): return [int(a[1:]) for a in A if a.startswith('q')]
def wbits(op, A): return [int(a[1:]) for a in A if a.startswith('b')]   # HMR / BIT_INVERT write their bit

def liveness(body, nq, nb, seed=7, xs=None):
    """after[i][q] for each q touched by op i: is q nonzero in some lane after op i; plus initial liveness."""
    xs = np.arange(1, MAXX + 1, dtype=np.int64) if xs is None else xs
    tr = Tracer(xs, nq, nb, np.random.default_rng(seed))
    init = [bool(tr.q[q].any()) for q in range(nq)]
    after = []; cur = list(init); peak = sum(init); prof = []
    for op, A, cs in body:
        subs = to_ops([(op, A, cs)])
        for o, a, c in subs: tr.step(o, a, c)
        d = {}
        for q in qubits(A):
            v = bool(tr.q[q].any()); d[q] = v; cur[q] = v
        after.append(d); prof.append(sum(cur))
    return init, after, np.array(prof)

ZROLE = {'CX': (0,), 'CCX': (0, 1), 'CSWAP': (0,), 'CZ': (0, 1), 'CCZ': (0, 1, 2), 'Z': (0,), 'Z_POW': (0,)}

def roles(op, A):
    """(qubit, is_read) per qubit argument; a read only uses the qubit in the Z basis (control or diagonal phase),
    so reads of the same qubit commute and do not change its value."""
    qa = [a for a in A if a.startswith('q')]
    zr = ZROLE.get(op, ())
    return [(int(a[1:]), k in zr) for k, a in enumerate(qa)]

def dag(body):
    """read/write DAG per qubit and per classical bit (writes keep their order; reads sit between the same writes)."""
    lastw = {}; reads = {}; blastw = {}; breads = {}
    preds = [set() for _ in body]
    for i, (op, A, cs) in enumerate(body):
        for q, rd in roles(op, A):
            if q in lastw: preds[i].add(lastw[q])
            if rd: reads.setdefault(q, []).append(i)
            else:
                preds[i].update(reads.get(q, [])); reads[q] = []; lastw[q] = i
        for b in cs:
            if b in blastw: preds[i].add(blastw[b])
            breads.setdefault(b, []).append(i)
        for b in wbits(op, A):
            if b in blastw: preds[i].add(blastw[b])
            preds[i].update(breads.get(b, [])); breads[b] = []; blastw[b] = i
    for i in range(len(body)): preds[i].discard(i)
    return preds

def schedule(body, init, after, preds, nq):
    n = len(body); succ = [[] for _ in range(n)]; npred = [len(p) for p in preds]
    for i, p in enumerate(preds):
        for j in p: succ[j].append(i)
    cur = list(init)
    def delta(i):
        return sum(int(v) - int(cur[q]) for q, v in after[i].items())
    ready = [i for i in range(n) if npred[i] == 0]; heapq.heapify(ready)
    order = []; live = sum(cur); prof = []
    while ready:
        # prefer the first ready op that does not add a live qubit; else the first ready op
        pick = None; tmp = []
        while ready:
            i = heapq.heappop(ready)
            if delta(i) <= 0: pick = i; break
            tmp.append(i)
        if pick is None: pick = tmp.pop(0)
        for i in tmp: heapq.heappush(ready, i)
        for q, v in after[pick].items(): cur[q] = v
        live = sum(cur); prof.append(live); order.append(pick)
        for s in succ[pick]:
            npred[s] -= 1
            if npred[s] == 0: heapq.heappush(ready, s)
    assert len(order) == n
    return order, np.array(prof)

if __name__ == '__main__':
    head, body = flatten(sys.argv[1])
    allq = [q for op, A, cs in body for q in qubits(A)]
    nq = 1 + max(allq); nb = 1 + max([b for op, A, cs in body for b in list(cs) + wbits(op, A)] + [0])
    init, after, prof0 = liveness(body, nq, nb)
    print('ops', len(body), 'peak before', prof0.max(), 'ops at peak', int((prof0 == prof0.max()).sum()), flush=True)
    preds = dag(body)
    order, prof = schedule(body, init, after, preds, nq)
    print('peak after', prof.max(), 'ops at peak', int((prof == prof.max()).sum()), flush=True)
    emit(head, [body[i] for i in order], sys.argv[2])

def forced(body, init, after, order, nq):
    """events in the new order where an op takes the live count to the peak: (op index, op, qubits live just before)."""
    cur = list(init); ev = []
    for i in order:
        before = sum(cur)
        for q, v in after[i].items(): cur[q] = v
        if sum(cur) > before and sum(cur) == 36: ev.append((i, body[i], [q for q in range(nq) if cur[q]]))
    return ev
