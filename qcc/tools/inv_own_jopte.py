# own (even-C2 variant): joint per-cell search of (dC1, dC2, dC0) against the exact verifier error over every x (all s, dropped bits)
import sys, numpy as np, time
T='/home/user/kaggle-competitions/.claude/worktrees/agent-a6feb63a77b238547/qcc/tools'; sys.path.insert(0,T)
import inv_own_horner as HM, inv_own_pm as PM
PM.use()
K,p=9,2; tab=sys.argv[1]; lc=int(sys.argv[2]); F=[int(v) for v in sys.argv[3:6]][::-1]; out=sys.argv[6]
obj=sys.argv[7] if len(sys.argv)>7 else 'ratio'
C=np.load(tab).astype(np.int64)
x=np.arange(1,HM.MAXX+1,dtype=np.int64); bl=np.floor(np.log2(x)).astype(np.int64); s=(21-bl)//2; M=x<<(2*s)
a=M>>(22-K); drop=F[0]+10-lc
ref=1/np.sqrt(x.astype(np.float64)); tol=ref*2.0**-24; tmin=tol.min()
NC=1<<K; best=np.full(NC,np.inf); bC=C.copy()
RE=int(sys.argv[8]) if len(sys.argv)>8 else 256
USED=np.bincount(a,minlength=NC)>0   # cells reached by some x; the others keep the input table
RE2=int(sys.argv[9]) if len(sys.argv)>9 else 128   # cells 128..RE2-1 need C2 = 0 mod 4 (second halving)
REG2=np.zeros(NC,bool); REG2[128:RE2]=True
REG=np.zeros(NC,bool); REG[128:RE]=True   # cells whose C2 must be even (R2 held halved while idle)
t0=time.time()
for d1 in range(-6,7):
  for d2 in range(-2,3):
    Cv=C.copy(); Cv[1]+=d1; Cv[2]+=d2
    try: R0=HM.horner(K,p,F,Cv,M)
    except AssertionError: continue
    for d0 in range(-16,17):
        Y=(R0+d0)<<s; Y=(Y>>drop)<<drop
        e=np.abs(Y*2.0**-(F[0]+10)-ref)
        r=e/tol if obj=='ratio' else (e-tol)/tmin
        mx=np.full(NC,-np.inf); np.maximum.at(mx,a,r)
        mx[REG & (Cv[2]%2==1)]=np.inf
        mx[REG2 & (Cv[2]%4!=0)]=np.inf
        okR=np.ones(NC,bool); np.logical_and.at(okR,a,((R0+d0)>>(F[0]-1))==1)   # keep R0's top bits 01 (trim)
        mx[~okR]=np.inf
        m=(mx<best)&USED; best[m]=mx[m]
        bC[0,m]=Cv[0,m]+d0; bC[1,m]=Cv[1,m]; bC[2,m]=Cv[2,m]
    print(d1,d2,'best so far %.4f'%best[128:].max(),'%.0fs'%(time.time()-t0),flush=True)
r=HM.check(K,p,F,bC,lc); print('check',lc,{k:r[k] for k in ('worst','margin','n_rot','c_rot')})
np.save(out,bC)
