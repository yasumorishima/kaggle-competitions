# run from the scratchpad root; inputs: data/qcc/ovf1210/ph19.npz (+_err.npy) from qcc_inv/tools/phase.py + err.py on 19ac00a3
# own code (12-10, #43): oracle overflow correction on chosen classes, optional rotation drops, then max-margin LP refit
# of the remaining rotation angles over all 3,133,452 x (cutting planes). usage: ovf_lp.py cls_list drop_list [qmode]
import sys, math, numpy as np
from fractions import Fraction
from scipy.optimize import linprog
d=np.load('data/qcc/ovf1210/ph19.npz'); F=d['F']; ang=[Fraction(a) for a in d['ang']]
E=np.load('data/qcc/ovf1210/ph19_err.npy'); e=E[0].copy(); tol=E[1]
N=len(e); xs=np.arange(1,N+1); bl=np.array([int(x).bit_length() for x in xs]); cl=(22-bl)//2
fix=[int(v) for v in sys.argv[1].split(',')] if sys.argv[1] != '-' else []
drop=[int(v) for v in sys.argv[2].split(',')] if sys.argv[2] != '-' else []
qsrc=sys.argv[3] if len(sys.argv)>3 else 'oracle'
def units(a):
    u=((a.numerator<<64)//a.denominator+1)>>1; u&=(1<<64)-1
    return u-(1<<64) if u>=1<<63 else u
L=2.0**28
if qsrc=='oracle':
    for c in fix:
        k=cl==c; u=L*2.0**c; e[k]-=np.round(e[k]/u)*u
else:  # q from file (int8 array over all x), weight 2^cls LSB
    q=np.load(qsrc).astype(np.float64); k=np.isin(cl,fix); e[k]-=q[k]*L*2.0**cl[k]
for i in drop: e-=F[i].astype(np.float64)*float(units(ang[i]))  # drop AFTER the overflow fix
free=[i for i,a in enumerate(ang) if (a*4).denominator!=1 and i not in drop]; n=len(free)
S=1e8; Ff=F[free]
act=set(np.argsort(np.abs(e)-tol)[-6000:].tolist())
for it in range(100):
    I=np.array(sorted(act)); A=Ff[:,I].T.astype(np.float64)/1.0
    c=np.zeros(n+1); c[-1]=-1   # maximize margin m: |e+A d| <= tol - m
    Aub=np.vstack([np.hstack([A,np.ones((len(I),1))]),np.hstack([-A,np.ones((len(I),1))])])
    bub=np.concatenate([(tol[I]-e[I])/S,(tol[I]+e[I])/S])
    r=linprog(c,A_ub=Aub*np.r_[np.ones(n)*1.0,1/S*S][None,:] if False else np.hstack([Aub[:,:n],Aub[:,n:]]),b_ub=bub,
              bounds=[(-1e5,1e5)]*n+[(None,None)],method='highs')
    dl=r.x[:n]*S
    e2=e+np.asarray(sum(Ff[k].astype(np.float64)*dl[k] for k in range(n)))
    mm=tol-np.abs(e2); mn=mm.min()
    if mn>=r.x[-1]*S*(1-1e-7)-1: break
    act|=set(np.argsort(mm)[:4000].tolist())
nrot=n
eps=math.pi*mn/2**64/nrot if mn>0 else float('nan')
T=0.56*math.log2(1/eps)+5.3 if mn>0 else float('nan')
print(f'fix cls {fix} drop {drop} q={qsrc}: nrot {nrot} worst ratio {np.max(np.abs(e2)/tol):.4f} min margin {mn:.4g} ({mn/5.88e7:.2f}x) eps {eps:.3e} T/rot {T:.2f} rotC {nrot*T/4:.2f}')
