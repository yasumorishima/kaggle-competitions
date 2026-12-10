"""(own) Q-B step 1: analyse the lifetime table from dqi_life.c.
Occupancy profile (live qubits over time), for each target Q' = NQ-k the windows where occupancy > Q' (count, total ops,
expected Toffoli/shot inside), the Toffoli density per region, and which qubits/registers are live at the peaks.
usage: python3 dqi_life_ana.py <prefix> <meta.json> [L lanes]"""
import sys, json, numpy as np
pre, meta = sys.argv[1], json.load(open(sys.argv[2])); L = meta['L']; NQ = meta['NQ']
S = set(x for v in meta['S'].values() for x in v)
seg = np.loadtxt(pre + '.segs', dtype=np.int64).reshape(-1, 3)
blk = np.loadtxt(pre + '.blocks', dtype=np.int64).reshape(-1, 5)
BS = int(blk[1, 0] - blk[0, 0]); nops = int(blk[-1, 0] + BS)
print(f'segments {len(seg)}  ops ~{nops:,}  T/shot {blk[:,3].sum()/L:,.1f}  static tof ops {blk[:,4].sum():,}')
# exact occupancy change points
ev = np.concatenate([np.stack([seg[:, 1], np.ones(len(seg), np.int64)], 1), np.stack([seg[:, 2], -np.ones(len(seg), np.int64)], 1)])
ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]
t = ev[:, 0]; occ = np.cumsum(ev[:, 1])
# collapse same-time events
last = np.r_[t[1:] != t[:-1], True]; t, occ = t[last], occ[last]
dt = np.diff(t, append=nops)
print('max occupancy', occ.max())
Tcum = np.r_[0, np.cumsum(blk[:, 3])] / L  # expected T before block i
def Tbetween(a, b):  # approx by block
    return Tcum[min(b // BS, len(blk))] - Tcum[a // BS]
print('\n k  Q\'   windows  ops_over   T/shot_inside_windows  (windows = maximal intervals with occupancy > NQ-k)')
rows = []
for k in [1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60]:
    m = occ > NQ - k
    st = np.flatnonzero(m & ~np.r_[False, m[:-1]]); en = np.flatnonzero(m & ~np.r_[m[1:], False])
    W = [(int(t[a]), int(t[b] + dt[b])) for a, b in zip(st, en)]
    Tin = sum(Tbetween(a, b) for a, b in W)
    over = int(((occ - (NQ - k)).clip(0) * dt).sum())  # qubit-ops above the line
    rows.append((k, NQ - k, len(W), int(sum(b - a for a, b in W)), Tin, over))
    print(f'{k:3d} {NQ-k:4d} {len(W):8d} {rows[-1][3]:12,d} {Tin:14,.1f}   qubit-ops above line {over:,}')
# coarse profile: per 1M ops max occupancy and T
print('\nprofile per 2M ops: start  max_occ  min_occ  T/shot')
G = max(1, 2_000_000 // BS)
for i in range(0, len(blk), G):
    b = blk[i:i + G]
    print(f'{b[0,0]:>12,d} {b[:,1].max():4d} {b[:,2].min():4d} {b[:,3].sum()/L:10,.1f}')
# at the 900 peaks: which qubits are live, and live-time of ancillas
anc = seg[[s not in S for s in seg[:, 0]]]
print('\nancilla segments', len(anc), ' syndrome-qubit segments', len(seg) - len(anc))
json.dump({'t': t.tolist(), 'occ': occ.tolist(), 'rows': rows}, open(pre + '.occ.json', 'w'))
