import sys; sys.path.insert(0, __import__('os').path.dirname(__file__))
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from cox1 import coxfit
R='/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'; TK='/tmp/claude-0/s/189823155264/scratchpad/tasks'
b=pd.read_csv(f'{R}/train.csv'); pm=pd.read_csv(f'{R}/train/PriorMED.csv'); t=b.PROGRESSDAY.values.astype(float); e=b.PROGRESS.values; n=len(t)
B2=b.USUBJID.isin(set(pm[pm.PTMEDSET==3].USUBJID)).values.astype(float)
zN=np.load(f'{TK}/nv-coxN2/ref_oof.npz'); G=np.load(f'{TK}/nv-agent/g.npz')
for s in (100,101,102):
    f=list(StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e))
    gr=np.empty(n)
    for _,va in f: gr[va]=rankdata(G[f'real_{s}'][va])/len(va)
    S=zN[f'0_{s}']+2*gr
    bb,se=coxfit(S[:,None],t,e); r,rse=coxfit(np.c_[S,B2],t,e)
    print(s,'slope',bb.round(3),'dScore B2',round(S[B2==1].mean()-S[B2==0].mean(),3),'implied logHR',round(bb[0]*(S[B2==1].mean()-S[B2==0].mean()),3),'resid B2',r.round(3),rse.round(3))
pre=(b.MENOSTAT==1).values.astype(float); fl=(b.THERAPY1==1).values
for s in (100,):
    f=list(StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e)); gr=np.empty(n)
    for _,va in f: gr[va]=rankdata(G[f'real_{s}'][va])/len(va)
    S=zN[f'0_{s}']+2*gr
    m=(B2==0)&(~fl)   # 1L non-fulvestrant: cohort A vs B1 analogue
    for nm,x in (('pre(1L,AI)',pre),):
        d=S[m&(x==1)].mean()-S[m&(x==0)].mean(); print(nm,'n',int(x[m].sum()),'implied',round(0.294*d,3),'marginal',coxfit(x[m][:,None],t[m],e[m]))
    print('S sd',S.std())
