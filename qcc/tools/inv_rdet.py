"""Add a function test to the dense scan (own code, 12-09): a pebble needs q to be determined by the other live qubits
at r. Entries where it is not (on nsample lanes, two HMR seeds) become ('nonfunc', inf). usage: inv_rdet.py in.kmx rscan.pkl nsample"""
import sys, pickle, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
import inv_fsupport as F
kmx, p, ns = sys.argv[1], sys.argv[2], int(sys.argv[3])
segs, out = pickle.load(open(p, 'rb'))
times = sorted(set(k[3] for k, v in out.items() if v[0] != 'nonfunc'))
bad = 0
for seed in (1, 2):
    for c0 in range(0, len(times), 200):
        chunk = times[c0:c0 + 200]; snaps = F.snapshots(kmx, chunk, ns, seed=seed); cs = set(chunk)
        for k in [k for k in out if k[3] in cs and out[k][0] != 'nonfunc']:
            st = snaps[k[3]]; q = k[0]
            live = [j for j in range(36) if j != q and st[j].any()]
            if not F.determined(st, q, live): out[k] = ('nonfunc', 10 ** 6); bad += 1
        del snaps
    print('seed', seed, 'nonfunc so far', bad, flush=True)
pickle.dump((segs, out), open(p, 'wb'))
from collections import Counter; print(Counter(v[0] for v in out.values()))
