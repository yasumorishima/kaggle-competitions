# (own, Q-C) classical op-level model of the record-free quotient-level EEA used by dqi_own_gen2.py
# usage: python3.13 -I dqi_own_qmodel.py <b> <n> <m> <shots>   (host dir is set inside)
# classical op-level model of the record-free quotient-level EEA (own design)
import sys, collections
sys.path.insert(0,'/home/user/kaggle-competitions/qcc/tools')
H0='/tmp/claude-0/-home-user-kaggle-competitions/e14dc4c1-b1cc-5b07-bb7b-e4b5776308f1/scratchpad/qcc/host'
Bf,N,M,SH=map(int,sys.argv[1:5]); sys.argv=[sys.argv[0],H0,str(Bf),str(N),str(M),'1']
import dqi_own_ref as R, numpy as np
mul,inv=R.mul,R.inv
def inv0(a): return inv(a) if a else 0
l=N//2; TOP=N; HV=l+2; LUV=l+5
def rot_up(a,k):   # new[i]=old[i-k]
    for _ in range(k): a.insert(0,a.pop())
def rot_dn(a,k):
    for _ in range(k): a.append(a.pop(0))
def run(S):
    A=[0]*(N+1); A[TOP]=1
    Bq=[0]+list(S)
    U=[0]*LUV; V=[0]*LUV; V[HV]=1
    hist=[]; fail=False; prev=0
    for it in range(l):
        hb = 1 if Bq[TOP]==0 else 0
        k2 = 1 if (prev and not hb) else 0
        if prev and hb and it>0 and hist and hist[-1]: pass
        hist.append(hb)
        ib=inv0(Bq[TOP])
        d0=mul(A[TOP],ib)
        for b in range(N+1): A[b]^=mul(d0,Bq[b])
        d1=mul(A[TOP-1],ib)
        for b in range(1,N+1): A[b-1]^=mul(d1,Bq[b])
        d2=mul(A[TOP-2],ib) if k2 else 0
        for b in range(2,N+1): A[b-2]^=mul(d2,Bq[b])
        # cofactor: U frame shifted down by k2 so the quotient terms land at fixed indices H+1, H, H-1
        if k2: rot_dn(U,1)
        H=HV
        assert U[-1]==0 and U[0]==0
        for i in range(LUV-1): U[i+1]^=mul(d0,V[i])
        for i in range(LUV): U[i]^=mul(d1,V[i])
        for i in range(1,LUV): U[i-1]^=mul(d2,V[i])
        if not hb:
            lv=inv0(V[H]); r0=mul(U[H+1],lv); r1=mul(U[H]^mul(r0,V[H-1]),lv)
            r2=mul(U[H-1]^mul(r0,V[H-2])^mul(r1,V[H-1]),lv) if k2 else 0
            if (r0,r1,r2)!=(d0,d1,d2): fail=True
        if not hb:
            if any(A[TOP-1-k2:]): fail=True
            A,Bq,U,V=Bq,A,V,U
            rot_up(Bq,2+k2)
            rot_dn(V,1); rot_dn(U,1+k2)
        else:
            rot_up(Bq,1)
        prev=hb
        if prev and hb and len(hist)>=2 and hist[-2]==1 and not fail:
            pass
    # k>=3 detection: two B-shifts in a row followed by a quotient handled as k2 only -> mark
    return A,Bq,U,V,hist,fail
spec=R.V.ProblemSpecDQI.benchmark_instance(m=M,n=N,degree=Bf); T=R.V.FieldTables(R.km.GF2Field(Bf))
syn,mb,ph=R.V.sample_shots(spec,T,np.random.default_rng(31),SH)
bad=0;tot=0;fl=0;why=collections.Counter()
for s in range(SH):
    S=[int(v) for v in syn[s]]
    if not any(S): continue
    tot+=1
    sig,om=R.sugiyama(S,N)
    A,Bq,U,V,hist,fail=run(S)
    fl+=fail
    # sigma from V (head at HV): V[d] at d - dV + HV ; read trimmed
    dV=R.deg(sig); cand=[V[d-dV+HV] for d in range(dV+1)]
    omc=[Bq[d-(l-1)+TOP] for d in range(l)]
    c=mul(sig[-1],inv0(cand[-1])) if cand[-1] else 0
    ok=[mul(c,x) for x in cand]==list(sig)
    okw = R.trim([mul(c,x) for x in omc])==R.trim(list(om))
    if not (ok and okw): bad+=1; why[(len(cand),len(sig),ok,okw,fail)]+=1
print('b',Bf,'tot',tot,'bad',bad,'recov/window fails',fl, why.most_common(5))
