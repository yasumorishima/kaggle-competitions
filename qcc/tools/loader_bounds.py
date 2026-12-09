# own code (12-10, kaggle-notes #23): counting bounds of the separable bank x low loader model, per loader, for W = 8 (type B
# split) and W = 16 (type A split), against the frontier Toffoli counts. A product (alpha + lam)(beta + mu) with output mask c
# covers the pair c(x)lam, c(x)mu of the bank-slice space V (dim v) inside Z (x) F2^(W-1); parameters per product
# (z-1) + 2(nx-2), conditions v (z nx - 2r)  ->  r >= v z nx / ((z-1) + 2(nx-2) + 2v). L1 = full bank decoder + low decoder
# minus the gauge features (b5^b6 of the words, pass-invariant low functions).
# usage: python3 -I loader_bounds.py <dir with a0..a14.kmx (n11.kmx for k = 11)> <base.npz>
import sys, numpy as np, math
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import load, Span
W0, BASE = sys.argv[1], sys.argv[2]
def iv(M): return int(''.join(map(str,np.asarray(M,np.uint8).reshape(-1).tolist())),2)
for k in range(15):
    f='n11' if k==11 else f'a{k}'
    X=load(f'{W0}/{f}.kmx', BASE, k); A=X['A']
    def bits(v): return np.unpackbits(np.frombuffer(v.to_bytes((2*A+7)//8,'little'),np.uint8),bitorder='little')[:2*A]
    D=np.array([bits(d)[:A] for d in X['delta']])
    # gauge: invariant low-only word combos b5^b6
    ad=np.arange(A); gauge=Span()
    for j in range(5):
        b=bits(X['basis0'][1+len(X['sel'])+7*j+5]^X['basis0'][1+len(X['sel'])+7*j+6])
        if (b[:A]==b[A:]).all() and all(len(set(b[:A][(ad&15)==x]))==1 for x in range(16)):
            # low-only function of 4 bits: nonlinear part
            gauge.add(iv(b[:A][:16]))
    lin=Span(); [lin.add(iv(((np.arange(16)>>i)&1))) for i in range(4)]; lin.add(iv(np.ones(16,np.uint8)))
    ng=sum(lin.add(v) for h,(v,c) in list(gauge.piv.items()))
    out=[f'k{k:2d} L1 {len(X["l1"]):3d} L2 {len(X["l2"]):3d} tot {len(X["l1"])+len(X["l2"]):3d} gauge {ng}']
    for w in (3,4):
        W=1<<w; NB=A//W; extra=A-NB*W
        G=D[:, :NB*W].reshape(35,NB,W); R=(G^G[:,:,:1]^G[:,:1,:]^G[:,:1,:1])[:,1:,1:]
        V=Span(); [V.add(iv(R[:,b,:])) for b in range(NB-1)]
        Z=Span(); [Z.add(iv(R[:,b,x])) for b in range(NB-1) for x in range(W-1)]
        z=Z.dim(); v=V.dim(); nx=W-1
        # pairs: params (z-1) + 2(nx-2) ; conditions v*(z*nx - 2r)
        r=math.ceil(v*z*nx/((z-1)+2*(nx-2)+2*v))
        nbanks=NB+(1 if extra else 0); bankL1=nbanks-1-(11-w); lowL1=(W-1-w)-ng
        out.append(f'W{W}: V {v} Z {z} bound r {r} + L1 {bankL1}+{lowL1} = {r+bankL1+lowL1}')
    print(' | '.join(out), flush=True)
