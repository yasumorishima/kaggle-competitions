# (own, Q-C F2) op-level model of dqi_own_gen3.py. usage: python3.13 -I dqi_own_f2bm_model.py <b> <n> <m> <shots> [LB]
# F2-a op-level model: BM with cyclic Bh buffer (LB=l+2), change bits, record stack, Omega in place on S_0..S_{l-1}
import sys, collections
sys.path.insert(0,'/home/user/kaggle-competitions/qcc/tools')
H0='/tmp/claude-0/-home-user-kaggle-competitions/e14dc4c1-b1cc-5b07-bb7b-e4b5776308f1/scratchpad/qcc/host'
Bf,N,M,SH=map(int,sys.argv[1:5]); LB=int(sys.argv[5]) if len(sys.argv)>5 else N//2+2
sys.argv=[sys.argv[0],H0,str(Bf),str(N),str(M),'1']
import dqi_own_ref as R, numpy as np
mul,inv=R.mul,R.inv
def inv0(a): return inv(a) if a else 0
l=N//2; W=(N+2).bit_length()+1; MASK=(1<<W)-1
def run(S):
    S=list(S); C=[1]+[0]*l; Bh=[0]*LB; Bh[1]=1; dl=0; rec=[0]*l; chb=[]; npush=0
    for r in range(N):
        d=S[r]
        for i in range(1,min(r,l)+1): d^=mul(C[i],S[r-i])
        sgn=(dl>>(W-1))&1; ch=int((not sgn) and d!=0); chb.append(ch)
        for i in range(1,l+1): C[i]^=mul(d,Bh[i])
        dc=inv0(d) if ch else 0
        for i in range(0,l+1): Bh[i]^=mul(dc,C[i])
        Bh=[Bh[-1]]+Bh[:-1]
        if sgn:
            if rec[-1]: return None,'stack'
            rec=[rec[-1]]+rec[:-1]; rec[0]=d; d=0; npush+=1
        if ch: d^=inv0(Bh[1])
        if d: return None,'dclr'
        dl=(~dl)&MASK if ch else (dl+1)&MASK
    for k in reversed(range(l)):
        for i in range(1,k+1): S[k]^=mul(C[i],S[k-i])
    return (C,S[:l],npush),None
spec=R.V.ProblemSpecDQI.benchmark_instance(m=M,n=N,degree=Bf); T=R.V.FieldTables(R.km.GF2Field(Bf))
syn,mb,ph=R.V.sample_shots(spec,T,np.random.default_rng(11),SH)
bad=collections.Counter(); tot=0; mp=0
for s in range(SH):
    S=[int(v) for v in syn[s]]
    if not any(S): continue
    tot+=1; out,err=run(S)
    if err: bad[err]+=1; continue
    C,Om,npush=out; mp=max(mp,npush)
    dC=R.pderiv(C); e=R.decode(S,N,M); e2={}
    for j in range(M):
        x=R.apow(-j)
        if R.peval(C,x)==0: e2[j]=mul(R.peval(Om,x),inv(R.peval(dC,x)))
    if e2!=e: bad['err']+=1
print('b',Bf,'LB',LB,'tot',tot,'bad',dict(bad),'max pushes',mp)
