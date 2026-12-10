"""(own) Q-B: for each snapshot from dqi_life.c (state at the 900-occupancy windows), the GF(2) affine rank of the live
qubits over the lanes. rank < live means a live qubit is an affine function of the others on these lanes (free by CNOT).
usage: python3 dqi_snap_rank.py <prefix> NQ W [MINPC: keep qubits set in >= MINPC and <= lanes-MINPC lanes]"""
import sys, numpy as np, collections
pre, NQ, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); MINPC = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rec = 8 + NQ * W * 8
data = np.memmap(pre + '.snap', dtype=np.uint8, mode='r')
n = len(data) // rec
def rank_rows(M):
    M = M.copy(); r = 0; rows, words = M.shape
    for w in range(words):
        for b in range(64):
            bit = np.uint64(1) << np.uint64(b)
            piv = np.flatnonzero(M[r:, w] & bit)
            if len(piv) == 0: continue
            p = r + piv[0]
            if p != r: M[[r, p]] = M[[p, r]]
            hit = np.flatnonzero(M[:, w] & bit); hit = hit[hit != r]
            M[hit] ^= M[r]; r += 1
            if r == rows: return r
    return r
res = collections.Counter(); low = []
for i in range(n):
    op = int(np.frombuffer(data[i * rec:i * rec + 8].tobytes(), np.int64)[0])
    Q = np.frombuffer(data[i * rec + 8:(i + 1) * rec].tobytes(), np.uint64).reshape(NQ, W)
    live = np.flatnonzero(Q.any(1))
    pc = np.array([sum(int(x).bit_count() for x in Q[i]) for i in live])
    dense = live[(pc >= MINPC) & (pc <= 64 * W - MINPC)]   # drop rarely-set / rarely-clear qubits (sampling artifacts)
    M = np.vstack([Q[dense], np.full((1, W), ~np.uint64(0), np.uint64)])
    r = rank_rows(M)
    res[(len(live), len(dense), len(dense) + 1 - r)] += 1
    if r < len(dense) + 1: low.append((op, len(live), len(dense), len(dense) + 1 - r))
print('(live, dense, affine deficiency) counts:', dict(res))
print('deficient snapshots', len(low), low[:20])
