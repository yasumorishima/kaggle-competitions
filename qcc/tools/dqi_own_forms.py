# (own, Q-C) state-size model of candidate one-set decoder forms (BM with consumed syndromes; EEA keeping (r_j,t_j,t_{j-1}))
# usage: python3.13 -I dqi_own_forms.py <b> <n> <m> <shots>
# (own) state-size model of candidate one-set forms, b12 n70, sampler shots
import sys, collections
sys.path.insert(0,'/home/user/kaggle-competitions/qcc/tools')
H0='/tmp/claude-0/-home-user-kaggle-competitions/e14dc4c1-b1cc-5b07-bb7b-e4b5776308f1/scratchpad/qcc/host'
Bf,N,M,SH=map(int,sys.argv[1:5]); sys.argv=[sys.argv[0],H0,str(Bf),str(N),str(M),'1']
import dqi_own_ref as R, numpy as np
mul,inv=R.mul,R.inv
spec=R.V.ProblemSpecDQI.benchmark_instance(m=M,n=N,degree=Bf); T=R.V.FieldTables(R.km.GF2Field(Bf))
syn,mb,ph=R.V.sample_shots(spec,T,np.random.default_rng(41),SH)
worstF2=0; hist_tot=0; cl0=0; tot=0; worstEEA3=0
for s0 in range(SH):
    S=[int(v) for v in syn[s0]]
    if not any(S): continue
    tot+=1
    # BM trajectory: L_r, length of B, lost scalars
    C=[1]; Bh=[0,1]; L=0; Ls=[]; LB=[]; lost=0
    for r in range(N):
        d=0
        for i in range(min(L,r)+1):
            if i<len(C): d^=mul(C[i],S[r-i])
        if d:
            newC=R.padd(C,[mul(d,t) for t in Bh])
            if 2*L<=r:
                di=inv(d); Bh=[0]+[mul(di,t) for t in C]; L=r+1-L
            else:
                Bh=[0]+Bh; lost+=1
            C=newC
        else: Bh=[0]+Bh
        Ls.append(L); LB.append(len(R.trim(list(Bh))))
    hist_tot+=lost
    # F2: syndromes still needed after iteration r: index >= min_{r'>r}(r'-L_{r'}) ; freed = that index
    for r in range(N):
        need_lo=min([rp-Ls[rp] for rp in range(r+1,N)] or [N])
        state = (N-need_lo) + (Ls[r]+1) + LB[r]
        worstF2=max(worstF2,state)
    # EEA with state (r_j, t_j, t_{j-1}): deg r_j + 1 + deg t_j + 1 + deg t_{j-1} + 1
    r0,r1,t0,t1=[0]*N+[1],R.trim(list(S)),[],[1]
    while R.deg(r1)>=N//2:
        q,rr=R.pdivmod(r0,r1); r0,r1,t0,t1=r1,rr,t1,R.padd(t0,R.pmul(q,t1))
        worstEEA3=max(worstEEA3,(R.deg(r1)+1)+(R.deg(t1)+1)+(R.deg(t0)+1))
print('b',Bf,'shots',tot,'F2 (BM, consumed syndromes) max regs',worstF2,'avg lost scalars',hist_tot/tot,'| EEA (r_j,t_j,t_{j-1}) max regs',worstEEA3,'| n',N)
