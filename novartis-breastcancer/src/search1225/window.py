# Q: do members/versions differ by >=0.02 in C restricted to pairs whose earlier (event) member falls in a time window?
import sys; sys.path.insert(0,'/home/user/kaggle-competitions/novartis-breastcancer/src')
import numpy as np, nvlib_n2 as L
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
R='/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'; T3='/tmp/claude-0/s/189823155264/scratchpad/tasks'
base,tabs=L.load_split(R,'train'); t=base.PROGRESSDAY.values.astype(float); e=base.PROGRESS.values.astype(int); n=len(t)
O=np.load('oof_versions.npz'); Z=np.load(T3+'/nv-coxN3/ref_n2_oof_100.npz')
def frk(v,s):
    o=np.empty(n)
    for _,va in StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e): o[va]=rankdata(v[va])/len(va)
    return o
mem={'tab_rmst':T3+'/nv-agent/g.npz','k183':T3+'/nv-coxN3/tabk183.npz','k365':T3+'/nv-agent/tabk365.npz','k548':T3+'/nv-coxN3/tabk548.npz','k730':T3+'/nv-coxN3/tabk730.npz'}
V={}
for s in (100,101,102):
    for k in ('cox0','coxD','coxF','coxDE'): V.setdefault(k,[]).append(frk(O[f'{k}_real_{s}'],s))
    V.setdefault('own4N2',[]).append(Z[f'0_{s}'])
    for k,f in mem.items(): V.setdefault(k,[]).append(frk(np.load(f)[f'real_{s}'],s))
    V.setdefault('coxN2',[]).append(Z[f'0_{s}']+2*V['tab_rmst'][-1])
M=((e[:,None]==1)&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(e[None,:]==0))))
wins=[(99,365),(365,730),(730,1100),(1100,9999)]
print('pairs per window', [int(M[(t>=a)&(t<b)].sum()) for a,b in wins], 'events', [int(((t>=a)&(t<b)&(e==1)).sum()) for a,b in wins])
def cw(r):
    d=r[:,None]-r[None,:]; K=M*((d>0)+0.5*(d==0)); out=[]
    for a,b in wins:
        rows=(t>=a)&(t<b); out.append(K[rows].sum()/M[rows].sum())
    return np.array(out+[K.sum()/M.sum()])
for k,vs in V.items():
    c=np.mean([cw(v) for v in vs],0); print('%-8s'%k,' '.join('%.4f'%x for x in c))
