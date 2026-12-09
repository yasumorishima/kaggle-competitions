# own code (12-10, kaggle-notes #42): the partial bank (addresses 1216-1218 = bank 152, x = 0..2) of a co-designed type-B loader.
# The L1 chain fixes ell(f) = f(bank 152), a linear functional. x = 1,2 double differences: 70 linear equations (+9 Lin);
# x = 0: 35 quadratic ones -> the mismatch eps (same 35 bits on the 3 rows) is sampled over the solution family.
# result (12-10): k1 and k5 rank 69 / consistent / 83 free dims; eps weight min 7-9 in 4,000 samples, some avoid b4-b6.
# usage (cwd with fac_<k>.pkl, base_c12b.npz): python3 -I loader_pbank.py <k> <found.pkl>
import sys, pickle, numpy as np
sys.path.insert(0,'/home/user/kaggle-competitions/qcc/tools'); sys.path.insert(0,'.')
import loader_wsynth as ws
from loader_wdesign import LIN, tov, NB
k=int(sys.argv[1]); R=pickle.load(open(f'fac_{k}.pkl','rb'))
# Z basis (needs ws globals): rebuild via FB
T=pickle.load(open(sys.argv[2],'rb')); key=T[0]; rows=T[4] if len(T)>4 else ws.CHEAP; ws.FB(key,rows)
w=np.load('base_c12b.npz')['words'].astype(np.int64); ref=NB-1
dl=(w[:,5*k:5*k+5]^(w[:,5*k-5:5*k] if k>0 else 0))
def D(o,a): j,b=divmod(o,7); return int((dl[a,j]>>b)&1)
def col(c):
    v=0
    for j in range(ws.NZ):
        if c>>j&1: v^=ws.ZB[j]
    return v
C=[col(c) for c in R['c']]
al=[tov(R['alpha'][i]) for i in range(len(C))]; be=[tov(R['beta'][i]) for i in range(len(C))]
rowsE=[]; rhs=[]
for o in range(35):
    for x in (1,2):
        r=D(o,1216+x)^D(o,1216)^D(o,8*ref+x)^D(o,8*ref)
        vec=0
        for i,c in enumerate(C):
            if c>>o&1:
                if R['lowy'][i]>>(x-1)&1: vec^=al[i]
                if R['lowx'][i]>>(x-1)&1: vec^=be[i]
        rowsE.append(vec); rhs.append(r)
for i,L in enumerate(LIN): rowsE.append(L); rhs.append(1 if i==0 else (152>>(i-1))&1)
M=np.array([[ (v>>j)&1 for j in range(NB)]+[r] for v,r in zip(rowsE,rhs)],np.uint8)
Rr,piv=ws.rref(M.copy())
print('equations',len(rowsE),'rank',len([p for p in piv if p<NB]),'consistent',NB not in piv,'free dims',NB-len([p for p in piv if p<NB]))
# x = 0 mismatch eps_o (35 bits, the same on the 3 partial rows once the x=1,2 equations hold), sampled over the family
import random
A_=M[:,:NB]; b_=M[:,NB]
Rr2,piv2=ws.rref(M.copy()); sol=np.zeros(NB,np.uint8)
for r,p in enumerate(piv2): sol[p]=Rr2[r,NB]
N=ws.null(A_)
dvec=[tov([D(o,8*b) for b in range(NB)]) for o in range(35)]
ab=[a&b for a,b in zip(al,be)]
def ell(mask,f): return bin(mask&f).count('1')&1
rng=random.Random(1); best=None; hist={}
for t in range(4000):
    x=sol.copy()
    for nv in N:
        if rng.random()<.5: x^=nv
    mk=tov(x); e=0
    for o in range(35):
        v=ell(mk,dvec[o])^D(o,1216)
        for i,c in enumerate(C):
            if c>>o&1: v^=(ell(mk,al[i])&ell(mk,be[i]))^ell(mk,ab[i])
        e|=v<<o
    hi=sum((e>>(7*j+b))&1 for j in range(5) for b in (4,5,6))
    w=bin(e).count('1'); hist[w]=hist.get(w,0)+1
    if best is None or (hi,w)<best[0]: best=((hi,w),e)
print('eps weight histogram',sorted(hist.items())[:8],'best (high bits b4-b6, weight)',best[0],'eps',hex(best[1]))
