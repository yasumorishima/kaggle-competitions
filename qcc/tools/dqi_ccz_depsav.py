import numpy as np, sys, json, itertools
W=16; L=64*W
dz=np.dtype([('op','<i8'),('ln','<i8'),('rank','<i4'),('depth','<i4'),('key','<u8',3),('m','<u8',W)])
z=np.fromfile(sys.argv[1]+'/ccz.bin',dz); deps=json.load(open(sys.argv[1]+'/deps.json'))
bits=np.unpackbits(z['m'].view(np.uint8),axis=1,bitorder='little')  # n,L
# all combinations of deps (2^24 too many) -> per connected component of deps sharing CCZ, enumerate
comp=[]; seen=set()
for i,d in enumerate(deps):
    if i in seen: continue
    S={i}; ch=True
    while ch:
        ch=False
        for j,e in enumerate(deps):
            if j not in S and any(set(e)&set(deps[k]) for k in S): S.add(j); ch=True
    seen|=S; comp.append(sorted(S))
best_total=0
for C in comp:
    best=0
    for mask in range(1,1<<len(C)):
        v=set()
        for t,k in enumerate(C):
            if mask>>t&1: v^=set(deps[k])
        v=sorted(v)
        if not v: continue
        k=bits[v].astype(np.int64).sum(0); s=np.maximum(0,2*k-len(v)).sum()/L
        best=max(best,s)
    best_total+=best; print('component deps',len(C),'ccz',len(set(sum((deps[k] for k in C),[]))),'best saving/shot %.4f'%best)
print('total best (per-component single lambda) %.4f'%best_total)
