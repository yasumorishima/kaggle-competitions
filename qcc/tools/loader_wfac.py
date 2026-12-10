# own code (12-10, kaggle-notes #42): bank parts alpha_i, beta_i and low parts of a new type-B product set (as loader_sched.py)
# usage (cwd with kmx/ and base_c12b.npz): python3 -I loader_wfac.py <k> <found.pkl> <score.pkl>  -> fac_<k>.pkl for loader_wdesign.py
import sys, pickle, numpy as np
sys.path.insert(0,'/home/user/kaggle-competitions/qcc/tools'); sys.path.insert(0,'.')
from loader_l2 import load, Span
import loader_wsynth as ws
def new_factors(k, f, sc):
    X=load(f'kmx/a{k}.kmx','base_c12b.npz',k); A=X['A']; NB=A//8
    T=pickle.load(open(f,'rb')); key,planes,Wr,S=T[:4]; rows=T[4] if len(T)>4 else ws.CHEAP
    res=pickle.load(open(sc,'rb'))[f]; kk,chg,tot=res
    fbm=ws.FB(key,rows); Rz=dict(ws.SLZ)
    piv={}
    for i,z in enumerate(ws.ZB): piv[z.bit_length()-1]=(z,1<<i)
    def zc(c35):
        t=0
        while c35:
            h=c35.bit_length()-1; z,m=piv[h]; c35^=z; t^=m
        return t
    for b,r,D in chg:
        x=r&7; e=127 if x==0 else 1<<(x-1)
        Rz[b]^=ws.vz(zc(D),e,ws.NZ)
    gens=[]
    for (c,a,bb) in S: gens.append(ws.vz(c,a,ws.NZ)); gens.append(ws.vz(c,bb,ws.NZ))
    G=Span()
    for i,v in enumerate(gens): assert G.add(v,1<<i)
    alpha=np.zeros((len(S),NB),np.uint8); beta=np.zeros((len(S),NB),np.uint8)
    for b in range(NB):
        r,cf=G.fred(Rz[b],0,True); assert r==0
        for i in range(len(S)):
            alpha[i,b]=cf>>(2*i)&1; beta[i,b]=cf>>(2*i+1)&1
    # x-factor = alpha(b)+low bb ; y-factor = beta(b)+low a  (as in loader_sched.py)
    return dict(X=X,S=S,alpha=alpha,beta=beta,lowx=[s[2] for s in S],lowy=[s[1] for s in S],c=[s[0] for s in S],chg=chg)
if __name__=='__main__':
    k=int(sys.argv[1]); R=new_factors(k,sys.argv[2],sys.argv[3]); X=R.pop('X')
    print('products',len(R['S']),'distinct low x',len(set(R['lowx'])),'low y',len(set(R['lowy'])))
    pickle.dump(R,open(f'fac_{k}.pkl','wb'))
