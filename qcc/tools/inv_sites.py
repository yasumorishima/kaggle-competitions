"""36-live sites of invsqrt: Toffolis inside, s-qubit idle windows, sites outside them (own analysis)."""
import pickle, sys, numpy as np
d=pickle.load(open(sys.argv[1],'rb')); cnt=d['cnt']; ops=d['ops']; tof=d['tof'].astype(int)
m=cnt==cnt.max(); idx=np.flatnonzero(np.diff(np.concatenate([[0],m.astype(int),[0]]))); segs=list(zip(idx[::2],idx[1::2]))
print('sites',len(segs),'Toffoli inside sites',sum(tof[a:b].sum() for a,b in segs),'total Toffoli ops',tof.sum())
for q in sys.argv[2:]:
    t=[i for i,(o,A,c) in enumerate(ops) if q in A]
    print(q,'touches',len(t),'gaps>3000',[(a,b) for a,b in zip(t,t[1:]) if b-a>3000])
