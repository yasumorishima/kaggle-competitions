# run from the scratchpad root; inputs: data/qcc/ovf1210/ph19.npz (+_err.npy) from qcc_inv/tools/phase.py + err.py on 19ac00a3
# own code (12-10, #43): oracle split of the invsqrt phase error into an integer-unit (overflow-like) part and a sub-unit part
import numpy as np
E=np.load('data/qcc/ovf1210/ph19_err.npy'); e=E[0]; tol=E[1]
N=len(e); xs=np.arange(1,N+1); bl=np.array([int(x).bit_length() for x in xs])
L=2.0**28  # LSB = 2^-36 turn
for name,cl in [('floor((22-bl)/2)',(22-bl)//2),('ceil',(23-bl)//2)]:
    u=L*2.0**cl; q=np.round(e/u); r=e-q*u
    print(name,'q range',q.min(),q.max(),' var share q-part %.3f'%(1-r.var()/e.var()),
          ' max ratio before %.4f after %.4f'%((np.abs(e)/tol).max(),(np.abs(r)/tol).max()),
          ' min margin before %.3g after %.3g (x%.2f)'%((tol-np.abs(e)).min(),(tol-np.abs(r)).min(),(tol-np.abs(r)).min()/(tol-np.abs(e)).min()))
    # per-class variance share in tol units
    for b in (22,21,20,16,12,8):
        m=bl==b; print('   bl',b,'std e/tol %.3f'%(e[m]/tol[m]).std(),'std r/tol %.3f'%(r[m]/tol[m]).std(),'q hist',np.unique(q[m],return_counts=True))
