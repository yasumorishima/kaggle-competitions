# own code (12-10, kaggle-notes #42): partial bank (addresses 1216-1218) of a co-designed type-B loader: pick the functional
# ell* (value of the bank functions at bank 152) with the x=1,2 equations (linear, 83-dim family) AND eps = 0 on the 35 x=0
# quadratic equations, by fixing all but ne coordinates and Gray-code exhaustive search (loader_fes.c; the b6 outputs copy b5,
# so 30 equations). result (12-10, k1 r7_1_95_21_11 = 7 cheap rows): 4 solutions with eps = 0 in one run of ne=32 (7 s).
# usage (cwd with base_c12b.npz): python3 -I loader_peps.py <k> <found.pkl> <fac.pkl> <seed> <ne> <reps>   (LOADER_FES = fes binary)
import sys, os, pickle, numpy as np
sys.path.insert(0,'/home/user/kaggle-competitions/qcc/tools'); sys.path.insert(0,'.')
import loader_wsynth as ws
from loader_wdesign import LIN, tov, NB
def prep(k, found, facf):
    R=pickle.load(open(facf,'rb'))
    T=pickle.load(open(found,'rb')); key=T[0]; rows=T[4] if len(T)>4 else ws.CHEAP; ws.FB(key,rows)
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
    Rr,piv=ws.rref(M.copy()); sol=np.zeros(NB,np.uint8)
    for r,p in enumerate(piv): sol[p]=Rr[r,NB]
    N=ws.null(M[:,:NB])
    dvec=[tov([D(o,8*b) for b in range(NB)]) for o in range(35)]
    return dict(R=R,C=C,al=al,be=be,sol=tov(sol),N=[tov(n) for n in N],dvec=dvec,D1216=[D(o,1216) for o in range(35)])
def par(x): return bin(x).count('1')&1
def eps(P, mk):
    e=0
    for o in range(35):
        v=par(mk&P['dvec'][o])^P['D1216'][o]
        for i,c in enumerate(P['C']):
            if c>>o&1: v^=(par(mk&P['al'][i])&par(mk&P['be'][i]))^par(mk&P['al'][i]&P['be'][i])
        e|=v<<o
    return e
import sys, os, random, pickle, subprocess
sys.path.insert(0,'/home/user/kaggle-competitions/qcc/tools'); sys.path.insert(0,'.')
k=int(sys.argv[1]); P=prep(k,sys.argv[2],sys.argv[3]); N=P['N']; n=len(N); s0=P['sol']; ne=int(sys.argv[5])
outs=[o for o in range(35) if o%7!=6]
def pack(e): return sum(((e>>o)&1)<<j for j,o in enumerate(outs))
rng=random.Random(int(sys.argv[4])); found=[]
for rep in range(int(sys.argv[6])):
    idx=rng.sample(range(n),ne); base=s0
    for j in range(n):
        if j not in idx and rng.random()<.5: base^=N[j]
    E=lambda s: pack(eps(P, base ^ (0 if s is None else s)))
    f0=E(0); fe=[E(N[j]) for j in idx]
    lines=[f'{ne} {f0:x}']+[f'{fe[a]^f0:x}' for a in range(ne)]
    for a in range(ne):
        for b in range(a+1,ne): lines.append(f'{E(N[idx[a]]^N[idx[b]])^fe[a]^fe[b]^f0:x}')
    out=subprocess.run([os.environ.get('LOADER_FES', './fes')],input='\n'.join(lines)+'\n',capture_output=True,text=True).stdout.split()
    for i in range(len(out)):
        if out[i]=='SOL':
            x=int(out[i+1],16); mk=base
            for a in range(ne):
                if x>>a&1: mk^=N[idx[a]]
            e=eps(P,mk); print('rep',rep,'solution eps',hex(e),flush=True)
            if e==0: found.append(mk)
    if found: break
if found: pickle.dump(dict(mk=found[0],all=found,k=k),open(f'ell_{k}.pkl','wb')); print('SAVED',len(found))
