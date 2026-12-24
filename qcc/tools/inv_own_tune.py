# own: per-cell integer tuning of (C1, C2) with C0 re-centred, to cut the worst relative error (free table change)
import sys, numpy as np, pickle
T='/home/user/kaggle-competitions/.claude/worktrees/agent-a6feb63a77b238547/qcc/tools'; sys.path.insert(0,T)
import inv_own_horner as HM, inv_own_pm as PM
PM.use()
K,p=9,2; lc=int(sys.argv[1]); F=[int(sys.argv[4]),int(sys.argv[3]),int(sys.argv[2])]
C=HM.recenter(K,p,F,PM.fit_tables(K,p,F))
M=np.arange(1<<20,1<<22,dtype=np.int64); a=M>>(22-K); NC=1<<K
gm=np.sqrt(M/2.0**20)
def cellworst(Cc):
    R0=PM.horner(K,p,F,Cc,M); rel=R0/2.0**F[0]*gm-1
    lo=np.full(NC,np.inf); hi=np.full(NC,-np.inf); np.minimum.at(lo,a,rel); np.maximum.at(hi,a,rel)
    return lo,hi
best=None
for d1 in (-2,-1,0,1,2):
  for d2 in (-1,0,1):
    Cc=C.copy(); Cc[1]+=d1; Cc[2]+=d2
    try: lo,hi=cellworst(Cc)
    except AssertionError: continue
    w=(hi-lo)/2
    if best is None: best=(w.copy(),np.zeros(NC,int),np.zeros(NC,int))
    m=w<best[0]; best[0][m]=w[m]; best[1][m]=d1; best[2][m]=d2
    print(d1,d2,'max halfwidth 2^%.3f'%np.log2(np.nanmax(w[1<<(K-2):])),flush=True)
Cn=C.copy(); Cn[1]+=best[1]; Cn[2]+=best[2]
Cn=HM.recenter(K,p,F,Cn)
print('tuned max halfwidth 2^%.3f'%np.log2(best[0][1<<(K-2):].max()))
r=HM.check(K,p,F,Cn,lc); print('check lc',lc,r)
np.save(f'Ctuned_{F[2]}_{F[1]}_{F[0]}_{lc}.npy', Cn)  # was a pickle; .npy loads without running code
