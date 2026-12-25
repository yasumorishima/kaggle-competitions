# (12-25 val) point C (obs and therapy-group-weighted w_equal_thirds, seeds 100-102) of the coxG member bundle with one member dropped / swapped / alone; run from the scratch nv-val dir (reads the stored member OOF files)
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
b=pd.read_csv('/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x/train.csv');t=b.PROGRESSDAY.values.astype(float);e=b.PROGRESS.values;n=len(t)
pre=(b.MENOSTAT==1).values;fulv=(~pre)&(b.THERAPY1==1).values;G3=[pre,fulv,~(pre|fulv)]
w=np.zeros(n)
for m in G3: w[m]=1/m.sum()
M=((e[:,None]==1)&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(e[None,:]==0)))).astype(float)
def C(r,ww):
    d=r[:,None]-r[None,:];K=M*((d>0)+.5*(d==0));return (ww@K@ww)/(ww@M@ww)
S=[100,101,102];F={s:list(StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e)) for s in S}
def frk(v,s):
    o=np.empty(n)
    for _,va in F[s]: o[va]=rankdata(v[va])/len(va)
    return o
o=np.load('../nv-agent/own.npz');g=np.load('../nv-agent/g.npz');pl=np.load('../nv-gam/mem_PL_100.npz');nn=np.load('mem_NN_100.npz');kn=np.load('mem_KN_100.npz')
mem={k:{s:frk(o[f'{k}_real_{s}'],s) for s in S} for k in ('cox','wb','gb','rsf')}
mem['G']={s:frk(g[f'real_{s}'],s) for s in S};mem['PL']={s:frk(pl[f'real_{s}'],s) for s in S};mem['NN']={s:frk(nn[f'real_{s}'],s) for s in S};mem['KN']={s:frk(kn[f'real_{s}'],s) for s in S}
def sc(wts):
    r=[];q=[]
    for s in S:
        v=sum(c*mem[k][s] for k,c in wts.items());r.append(C(v,w));q.append(C(v,np.ones(n)))
    return np.mean(q),np.mean(r)
base=dict(cox=1,wb=1,gb=1,rsf=1,G=2);b0=sc(base)
print('base obs %.4f weq %.4f'%b0)
for nm,wts in [('-cox',dict(base,cox=0)),('-wb',dict(base,wb=0)),('-gb',dict(base,gb=0)),('-rsf',dict(base,rsf=0)),('-G',dict(base,G=0)),
 ('PL4+2G',dict(PL=4,G=2)),('cox4+2G',dict(cox=4,G=2)),('gb+rsf only+2G',dict(gb=2,rsf=2,G=2)),('cox+wb only+2G',dict(cox=2,wb=2,G=2)),('alone cox',dict(cox=1)),('alone gb',dict(gb=1)),('alone rsf',dict(rsf=1)),('alone G',dict(G=1)),('alone NN',dict(NN=1)),('alone PL',dict(PL=1)),('alone KN',dict(KN=1)),('+KN w1',dict(base,KN=1)),('+NN w1',dict(base,NN=1))]:
    x=sc(wts);print('%-16s obs %+.4f weq %+.4f'%(nm,x[0]-b0[0],x[1]-b0[1]))
