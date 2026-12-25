# How noisy is the public obs half (~201 registry patients) for paired version differences? own code
import sys; sys.path.insert(0,'/home/user/kaggle-competitions/novartis-breastcancer/src')
import numpy as np, nvlib_n2 as L
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
from autocv import CMat
R='/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x'
base,tabs=L.load_split(R,'train'); t=base.PROGRESSDAY.values.astype(float); e=base.PROGRESS.values.astype(int); n=len(t)
O=np.load('oof_versions.npz'); Z=np.load('/tmp/claude-0/s/189823155264/scratchpad/tasks/nv-coxN3/ref_n2_oof_100.npz'); G=np.load('/tmp/claude-0/s/189823155264/scratchpad/tasks/nv-agent/g.npz')
def frk(v,s):
    o=np.empty(n)
    for _,va in StratifiedKFold(5,shuffle=True,random_state=s).split(np.arange(n),e): o[va]=rankdata(v[va])/len(va)
    return o
V={}
for s in (100,101,102):
    for k in ('cox0','coxC','coxD','coxF','coxDE'): V.setdefault(k,[]).append(frk(O[f'{k}_real_{s}'],s))
    V.setdefault('coxN2',[]).append(Z[f'0_{s}']+2*frk(G[f'real_{s}'],s))
    V.setdefault('own4N2',[]).append(Z[f'0_{s}'])
CM=CMat(t,e)
full={k:np.mean([CM.c(v) for v in vs]) for k,vs in V.items()}; print('full-registry OOF C', {k:round(x,4) for k,x in full.items()})
rng=np.random.default_rng(0); B=3000; m=201
pairs=[('cox0','coxD'),('cox0','coxC'),('cox0','coxF'),('coxF','coxD'),('coxN2','coxF'),('coxN2','own4N2'),('coxDE','coxD')]
res={p:[] for p in pairs}
for b in range(B):
    idx=rng.choice(n,m,replace=False); s=b%3
    C=CMat(t[idx],e[idx])
    cs={k:C.c(V[k][s][idx]) for k in V}
    for a,c in pairs: res[(a,c)].append(0.5*(cs[a]-cs[c]))
for p,v in res.items():
    v=np.array(v); print(p,'score-diff from obs half: mean %+.4f sd %.4f  P(first>second) %.3f'%(v.mean(),v.std(),(v>0).mean()), 'rho', round(np.mean([spearmanr(V[p[0]][s],V[p[1]][s])[0] for s in range(3)]),3))
# trial-half probe noise: 121 patients drawn from the trial-like 742 (proxy for the public trial stratum)
F0=L.build_features(base,tabs)
PX=np.where(((F0['ecog_ECOG_first']<=1)&(F0['THERAPY4']==0)&F0['ecog_n'].notna()&F0['qs_n'].notna()&F0['vs_n'].notna()).values)[0]
res={p:[] for p in pairs}
for b in range(B):
    idx=rng.choice(PX,121,replace=False); s=b%3; C=CMat(t[idx],e[idx])
    cs={k:C.c(V[k][s][idx]) for k in V}
    for a,c in pairs: res[(a,c)].append(0.5*(cs[a]-cs[c]))
print('--- 121-patient (public trial size) probe')
for p,v in res.items():
    v=np.array(v); print(p,'mean %+.4f sd %.4f'%(v.mean(),v.std()))
