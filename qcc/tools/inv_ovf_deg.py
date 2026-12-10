# run from the scratchpad root; inputs: data/qcc/ovf1210/ph19.npz (+_err.npy) from qcc_inv/tools/phase.py + err.py on 19ac00a3
# own code (12-10, #43): can the oracle overflow q (class 0, bits of q mod 8) be written as a GF(2) polynomial of degree<=d
# in the 36 wires at op t?  usage: degq.py t d nsamp
import sys, itertools, numpy as np
sys.path.insert(0,'/home/user/kaggle-competitions/qcc/tools')
from trace import parse, Tracer
t,dg,ns=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
ops=parse('data/qcc/inv1210/inv19.kmx')
E=np.load('data/qcc/ovf1210/ph19_err.npy'); e=E[0]
rng=np.random.default_rng(7); xs=np.sort(rng.choice(np.arange(2**20,3133453),ns,replace=False)).astype(np.int64)
q=(np.round(e[xs-1]/2.0**28).astype(np.int64))%8
nb=1+max([c for o,A,c in ops if c is not None]+[int(a[1:]) for o,A,c in ops for a in A if a.startswith('b')])
tr=Tracer(xs,36,nb,np.random.default_rng(3))
for i,(op,A,c) in enumerate(ops[:t]): tr.step(op,A,c)
U=lambda v: np.unpackbits(v.view(np.uint8),bitorder='little')[:len(xs)]
W=np.stack([U(tr.q[k]) for k in range(36)],1)
live=[k for k in range(36) if W[:,k].any() and not W[:,k].all()]
mons=[()]+[m for d in range(1,dg+1) for m in itertools.combinations(live,d)]
M=np.ones((ns,len(mons)),np.uint8)
for j,m in enumerate(mons):
    for k in m: M[:,j]&=W[:,k]
print('t',t,'live wires',len(live),'monomials',len(mons),'samples',ns)
for b in range(3):
    y=((q>>b)&1).astype(np.uint8)
    rows=[int(''.join(map(str,np.r_[M[s],y[s]])),2) for s in range(ns)]
    piv={}; incons=0
    for r in rows:
        while r>1:
            h=r.bit_length()-1
            if h in piv: r^=piv[h]
            else: piv[h]=r; break
        if r==1: incons+=1
    print(f'  q bit {b}: mean {y.mean():.3f}  fit deg<={dg}: {"YES" if incons==0 else "NO"} (inconsistent rows {incons}, rank {len(piv)})')
