import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/user/kaggle-competitions/novartis-breastcancer/src/search1226')
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from cox1 import coxfit
R='/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'; TK='/tmp/claude-0/s/189823155264/scratchpad/tasks'
b=pd.read_csv(f'{R}/train.csv'); ec=pd.read_csv(f'{R}/train/ECOG.csv')
t=b.PROGRESSDAY.values.astype(float); e=b.PROGRESS.values.astype(int); n=len(t)
eb=ec[ec.ECOGDAY<=14].sort_values('ECOGDAY').groupby('USUBJID').ECOG.last(); X=b.USUBJID.map(eb).values.astype(float)
SLOPE, TGT = 0.294, 0.21
zN=np.load(f'{TK}/nv-coxN2/ref_oof.npz'); G=np.load(f'{TK}/nv-agent/g.npz')
pre=(b.MENOSTAT==1).values; fulv=(~pre)&(b.THERAPY1==1).values; GRP=[pre,fulv,~(pre|fulv)]
weq=np.zeros(n)
for m in GRP: weq[m]=1/m.sum()
def cw(r,w):
    num=den=0.0
    o=np.argsort(t)
    for i in np.where(e==1)[0]:
        j=(t>t[i]); 
        if not j.any(): continue
        ww=w[i]*w[j]; d=r[i]-r[j]; num+=np.sum(ww*((d>0)+0.5*(d==0))); den+=np.sum(ww)
    return num/den
def shift(S, x):
    m=~np.isnan(x); out=S.copy()
    if m.sum()<10 or np.std(x[m])==0: return out, 0.0
    imp=SLOPE*np.polyfit(x[m],S[m],1)[0]; d=float(np.clip((TGT-imp)/SLOPE,0,TGT/SLOPE))
    xx=np.where(m,x,np.nanmean(x)); return out+d*xx, d
rng=np.random.default_rng(7); B=200
res={'obs':[], 'weq':[]}
for s in (100,101,102):
    f=list(StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e)); gr=np.empty(n); S2=np.empty(n); ds=[]
    for _,va in f: gr[va]=rankdata(G[f'real_{s}'][va])/len(va)
    S=zN[f'0_{s}']+2*gr
    for _,va in f:
        S2[va],d=shift(S[va],X[va]); ds.append(d)
    for nm,w in (('obs',np.ones(n)),('weq',weq)):
        res[nm].append(cw(S2,w)-cw(S,w))
    print(s,'delta per point',np.round(ds,2),'d obs',round(res['obs'][-1],4),'d weq',round(res['weq'][-1],4),flush=True)
# control: same per-point delta on a permuted ECOG
for k in range(3):
    Xp=rng.permutation(X); s=100
    f=list(StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e)); gr=np.empty(n); S2=np.empty(n)
    for _,va in f: gr[va]=rankdata(G[f'real_{s}'][va])/len(va)
    S=zN[f'0_{s}']+2*gr
    for _,va in f: S2[va],_=shift(S[va],Xp[va])
    print('control perm',k,'d obs',round(cw(S2,np.ones(n))-cw(S,np.ones(n)),4))
