# toy: how much trial C is at stake if a factor with prevalence p and true log-HR b_true is weighted b_model instead
import numpy as np, sys; sys.path.insert(0,'/home/user/kaggle-competitions/novartis-breastcancer/src')
from autocv import CMat
rng=np.random.default_rng(0)
def run(p,b_true,b_model,sig=1.2,n=346,reps=200):
    g=[]
    for r in range(reps):
        s=rng.normal(0,sig,n); a=(rng.random(n)<p).astype(float)
        eta=s+b_true*a; T=rng.exponential(np.exp(-eta))*700; Cc=rng.uniform(300,2500,n); t=np.minimum(T,Cc); e=(T<=Cc).astype(int)
        CM=CMat(t,e); g.append((CM.c(s+b_model*a),CM.c(s+b_true*a),CM.c(s)))
    return np.mean(g,0)
for p in (0.15,0.3,0.45):
    for bt in (np.log(1.8),np.log(2.3)):
        c=run(p,bt,0.3); print('p %.2f HRtrue %.1f  C(model b=0.3) %.4f  C(true b) %.4f  gain %+.4f  C(no factor) %.4f'%(p,np.exp(bt),c[0],c[1],c[1]-c[0],c[2]))
