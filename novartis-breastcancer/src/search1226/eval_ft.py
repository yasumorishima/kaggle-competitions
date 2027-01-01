"""(01-01) Paired evaluation of component FT (fine-tuned TabICL) on coxN's OOF (own4 zN + 2 x TabPFN rank).
Designs: obs (plain C) and w_equal_thirds (the 3 treatment groups weighted 1/3 each; the design that matched the public
order best, 12-25). Rows: +plain TabICL (paired control, LB 0.70 as coxICL), +FT, FT in place of TabPFN, +shuffled FT."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
R='/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'; TK='/tmp/claude-0/s/189823155264/scratchpad/tasks'
b=pd.read_csv(f'{R}/train.csv'); t=b.PROGRESSDAY.values.astype(float); e=b.PROGRESS.values.astype(int); n=len(t)
pre=(b.MENOSTAT==1).values; fulv=(~pre)&(b.THERAPY1==1).values; GRP=[pre,fulv,~(pre|fulv)]
weq=np.zeros(n)
for m in GRP: weq[m]=1/m.sum()
ev=np.where(e==1)[0]; J=[np.where(t>t[i])[0] for i in ev]
def cw(r,w):
    num=den=0.0
    for i,j in zip(ev,J):
        if len(j)==0: continue
        ww=w[i]*w[j]; d=r[i]-r[j]; num+=np.sum(ww*((d>0)+0.5*(d==0))); den+=np.sum(ww)
    return num/den
zN=np.load(f'{TK}/nv-coxN2/ref_oof.npz'); G=np.load(f'{TK}/nv-agent/g.npz'); rng=np.random.default_rng(3)
rows=[]; seeds=[int(s) for s in sys.argv[1].split(',')]
for s in seeds:
    import os; z=np.load(os.environ.get('NV_FTFILE', TK+'/nv-ft/ft{s}.npz').format(s=s)); f=list(StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e))
    rk=lambda v: np.concatenate([np.zeros(0)]) if False else None
    def frk(v):
        o=np.empty(n)
        for _,va in f: o[va]=rankdata(v[va])/len(va)
        return o
    gr,pl,ft=frk(G[f'real_{s}']),frk(z['plain']),frk(z['ft'])
    sh=ft.copy()
    for _,va in f: sh[va]=rng.permutation(sh[va])
    S0=zN[f'0_{s}']+2*gr
    V={'single plain':pl,'single ft':ft,'+plain w1':S0+pl,'+ft w1':S0+ft,'ft for TabPFN':zN[f'0_{s}']+2*ft,'+shuffled ft':S0+sh}
    for nm,w in (('obs',np.ones(n)),('weq',weq)):
        c0=cw(S0,w)
        for k,v in V.items():
            c=cw(-v if k.startswith('single') else v, w) if False else cw(v,w)
            rows.append(dict(seed=s,design=nm,ver=k,C=round(c,4),d=round(c-c0,4) if not k.startswith('single') else None))
        rows.append(dict(seed=s,design=nm,ver='coxN',C=round(c0,4),d=0.0))
T=pd.DataFrame(rows); pd.set_option('display.width',200)
print(T.pivot_table(index='ver',columns=['design','seed'],values='C').round(4).to_string())
print(T.dropna().groupby(['design','ver']).d.agg(['mean','min','max']).round(4).to_string())
T.to_csv(sys.argv[2],sep='\t',index=False)
