"""For pebbling windows of invsqrt: at chosen times r, is qubit q a function of the other live qubits, and what is a
minimal set of them that determines it (greedy elimination)? Sampled x (own code, 12-09).
usage: inv_fsupport.py in.kmx nsample q:r[,q:r...]"""
import sys, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from trace import parse, Tracer, MAXX

def snapshots(path, times, n, seed=1):
    ops = parse(path)
    rng = np.random.default_rng(seed)
    xs = np.unique(np.concatenate([rng.integers(1, MAXX + 1, n), np.arange(1, 2049), MAXX - np.arange(2048)])).astype(np.int64)
    tr = Tracer(xs, 36, 3000, np.random.default_rng(seed + 100))
    want = set(times); out = {}
    for i, (op, A, c) in enumerate(ops):
        if i in want:   # state before op i
            out[i] = np.unpackbits(tr.q.view(np.uint8), axis=1, bitorder='little')[:, :tr.n].astype(bool)
        tr.step(op, A, c)
    return out

def determined(st, q, S):
    if not S: return not (st[q].any() and not st[q].all())
    key = np.packbits(st[S].T, axis=1); kv = np.ascontiguousarray(key).view(np.dtype((np.void, key.shape[1]))).ravel()
    u, inv = np.unique(kv, return_inverse=True); ones = np.bincount(inv, weights=st[q]); tot = np.bincount(inv)
    return not ((ones > 0) & (ones < tot)).any()

def minsupport(st, q, order=None):
    live = [k for k in range(36) if k != q and st[k].any()]
    if not determined(st, q, live): return None
    S = list(live)
    for k in (order or live[::-1]):
        T = [v for v in S if v != k]
        if determined(st, q, T): S = T
    return S

if __name__ == '__main__':
    jobs = [tuple(int(v) for v in s.split(':')) for s in sys.argv[3].split(',')]
    snaps = snapshots(sys.argv[1], [r for q, r in jobs], int(sys.argv[2]))
    for q, r in jobs:
        S = minsupport(snaps[r], q)
        print(f'q{q} r={r} support', None if S is None else (len(S), S), flush=True)
