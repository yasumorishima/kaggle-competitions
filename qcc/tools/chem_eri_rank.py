# own code: rank of the shifted ERI needed for error_2 <= 20 mHa (unconstrained double factorization bound)
import numpy as np
d=np.load('../qcc1201/chem/base.npz'); tei=d['tei'].astype(float); S=d['S'].astype(float); N=76
Tt=tei.copy(); dg=np.arange(N); Tt[:,:,dg,dg]+=0.5*S[:,:,None]; Tt[dg,dg,:,:]+=0.5*S[None,:,:]
iu,ju=np.triu_indices(N); Tf=Tt.reshape(N*N,N*N); c=iu*N+ju
dw=np.where(iu==ju,1.0,np.sqrt(2.0))
Ms=Tf[np.ix_(c,c)]*dw[:,None]*dw[None,:]   # orthonormal symmetric basis
ev=np.linalg.eigvalsh(Ms)[::-1]
print('||Tt||',np.linalg.norm(Tf),'sum ev^2',np.sqrt((ev**2).sum()))
print('neg eigs', (ev<0).sum(), 'most neg', ev.min())
tail=np.sqrt(np.cumsum((ev**2)[::-1])[::-1])
for k in [100,200,300,350,400,414,450,500,600,800]:
    print(k, 'residual if best rank-k (pos part)', tail[k] if k<len(tail) else 0)
k=np.argmax(tail<0.02); print('rank for 0.02:',k)
