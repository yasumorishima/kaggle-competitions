"""(01-01) Paired evaluation on the coxKR base (own4 zN + 2 x rank of Kumo Tabular medium regressor).
Rows: 'large' = the large regressor in place of medium (weight 2); 'cls' = the classifier form (365/730/1095) in place of
medium; '+cls' = coxKR + classifier form at weight 1; '+cls shuffled' = control. usage: eval_kr.py seeds out.tsv"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
R='/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'; TK='/tmp/claude-0/s/189823155264/scratchpad/tasks'; KD=TK+'/nv-kumo/'
b=pd.read_csv(f'{R}/train.csv'); t=b.PROGRESSDAY.values.astype(float); e=b.PROGRESS.values.astype(int); n=len(t)
pre=(b.MENOSTAT==1).values; fulv=(~pre)&(b.THERAPY1==1).values
weq=np.zeros(n)
for m in (pre,fulv,~(pre|fulv)): weq[m]=1/m.sum()
ev=np.where(e==1)[0]; J=[np.where(t>t[i])[0] for i in ev]
def cw(r,w):
    num=den=0.0
    for i,j in zip(ev,J):
        if len(j)==0: continue
        ww=w[i]*w[j]; d=r[i]-r[j]; num+=np.sum(ww*((d>0)+0.5*(d==0))); den+=np.sum(ww)
    return num/den
zN=np.load(f'{TK}/nv-coxN2/ref_oof.npz'); rng=np.random.default_rng(5); rows=[]
for s in [int(x) for x in sys.argv[1].split(',')]:
    f=list(StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e))
    def frk(v):
        o=np.empty(n)
        for _,va in f: o[va]=rankdata(v[va])/len(va)
        return o
    ld=lambda nm: np.load(KD+nm)['kt'] if os.path.exists(KD+nm) else None
    med=frk(ld(f'kt_m_{s}.npz')); S0=zN[f'0_{s}']+2*med; V={}
    L=ld(f'kt_l_{s}.npz')
    if L is not None and not np.isnan(L).any(): V['large']=zN[f'0_{s}']+2*frk(L); V['single large']=frk(L)
    Cc=ld(f'kc_m_{s}.npz')
    if Cc is not None and not np.isnan(Cc).any():
        c=frk(Cc); sh=c.copy()
        for _,va in f: sh[va]=rng.permutation(sh[va])
        V.update({'cls':zN[f'0_{s}']+2*c,'+cls':S0+c,'+cls shuffled':S0+sh,'single cls':c})
    Kr=ld(f'kr_{s}.npz')
    if Kr is not None and not np.isnan(Kr).any():
        r=frk(Kr); sh=r.copy()
        for _,va in f: sh[va]=rng.permutation(sh[va])
        V.update({'krel':zN[f'0_{s}']+2*r,'+krel':S0+r,'+krel w2':S0+2*r,'+krel shuffled':S0+sh,'single krel':r})
    Mi=np.load(KD+f'mi_{s}.npz')['kt'] if os.path.exists(KD+f'mi_{s}.npz') else None
    if Mi is not None and not np.isnan(Mi).any():
        r=frk(Mi); sh=r.copy()
        for _,va in f: sh[va]=rng.permutation(sh[va])
        V.update({'mitra':zN[f'0_{s}']+2*r,'+mitra':S0+r,'+mitra shuffled':S0+sh,'single mitra':r})
    Lx=np.load(KD+f'lx_{s}.npz')['kt'] if os.path.exists(KD+f'lx_{s}.npz') else None
    if Lx is not None and not np.isnan(Lx).any():
        r=frk(Lx); sh=r.copy()
        for _,va in f: sh[va]=rng.permutation(sh[va])
        V.update({'limix':zN[f'0_{s}']+2*r,'+limix':S0+r,'+limix shuffled':S0+sh,'single limix':r})
    if Lx is not None and not np.isnan(Lx).any():
        S1=S0+frk(Lx); V['coxKRL']=S1
        for nm in ('kumo','limix'):
            P=np.load(KD+f'ps_{nm}_{s}.npz')['kt'] if os.path.exists(KD+f'ps_{nm}_{s}.npz') else None
            if P is not None and not np.isnan(P).any():
                r=frk(P); sh=r.copy()
                for _,va in f: sh[va]=rng.permutation(sh[va])
                V.update({f'KRL+ps_{nm}':S1+r,f'KRL+ps_{nm} shuffled':S1+sh,f'single ps_{nm}':r})
    V['single medium']=med
    for nm,w in (('obs',np.ones(n)),('weq',weq)):
        c0=cw(S0,w); rows.append(dict(seed=s,design=nm,ver='coxKR',C=round(c0,4),d=0.0))
        for k,v in V.items():
            c=cw(v,w); rows.append(dict(seed=s,design=nm,ver=k,C=round(c,4),d=None if k.startswith('single') else round(c-c0,4)))
T=pd.DataFrame(rows); pd.set_option('display.width',200)
print(T.pivot_table(index='ver',columns=['design','seed'],values='C').round(4).to_string())
print(T.dropna().groupby(['design','ver']).d.agg(['mean','min','max']).round(4).to_string())
T.to_csv(sys.argv[2],sep='\t',index=False)
