# global GF(2) rank of all CCZ cubic parts (trivectors) in the 64-bit hash projection; projected independence => true independence
import numpy as np, sys, itertools
W=16
dz=np.dtype([('op','<i8'),('ln','<i8'),('rank','<i4'),('depth','<i4'),('key','<u8',3),('m','<u8',W)])
z=np.fromfile(sys.argv[1]+'/ccz.bin',dz); n=len(z)
bits=((z['key'][:,:,None]>>np.arange(64,dtype=np.uint64))&np.uint64(1)).astype(np.uint8)  # n,3,64
T=np.array(list(itertools.combinations(range(64),3))); A,B,C=T[:,0],T[:,1],T[:,2]
rows=[]
for s in range(0,n,256):
    X=bits[s:s+256]; a=X[:,:,A]; b=X[:,:,B]; c=X[:,:,C]   # k,3,m
    det=(a[:,0]&(b[:,1]&c[:,2]^b[:,2]&c[:,1]))^(b[:,0]&(a[:,1]&c[:,2]^a[:,2]&c[:,1]))^(c[:,0]&(a[:,1]&b[:,2]^a[:,2]&b[:,1]))
    rows.append(np.packbits(det,axis=1))
M0=np.concatenate(rows); I=np.packbits(np.eye(n,dtype=np.uint8),axis=1); M=np.concatenate([M0,I],axis=1); NC=M0.shape[1]*8; print('matrix',M.shape)
r=0; nrow,ncol=M.shape[0],NC
for col in range(ncol):
    if r==nrow: break
    byte,bit=col>>3,7-(col&7)
    colv=(M[r:,byte]>>bit)&1; nz=np.nonzero(colv)[0]
    if len(nz)==0: continue
    p=r+nz[0]; M[[r,p]]=M[[p,r]]
    rest=np.nonzero((M[:,byte]>>bit)&1)[0]; rest=rest[rest!=r]
    M[rest]^=M[r]; r+=1
print('n',n,'rank',r)
deps=[]
for i in range(r,nrow):
    v=np.unpackbits(M[i,M0.shape[1]:])[:n]; deps.append(np.nonzero(v)[0].tolist())
import json; json.dump(deps,open(sys.argv[1]+'/deps.json','w'))
pc=lambda a: int(np.unpackbits(a.view(np.uint8)).sum())
for d in deps:
    print(len(d),[(int(z['ln'][i]),pc(z['m'][i])) for i in d][:8], 'xor pop',pc(np.bitwise_xor.reduce(z['m'][d],axis=0)))
