"""(dqi_t2_parity.py) For a dqi_stage_snap.py pickle, check q455 (L odd) and q438 (L even) against the true error count over passing and failing lanes.
usage: python dqi_t2_parity.py <snap.pkl>"""
import pickle,sys
d=pickle.load(open(sys.argv[1],'rb'));lanes=d['lanes'];S=d['snaps']
nf=sum(1 for l in lanes if l[0]=='FAIL')
for n in sorted(S):
    for qq in ('q455','q438'):
        v=S[n].get(qq,0)
        bits=[(v>>i)&1 for i in range(len(lanes))]
        Ls=[len(l[2][0]) for l in lanes]
        # pass lanes: does bit == L odd (q455) / L even (q438)?
        ok_odd=sum(1 for i in range(nf,len(lanes)) if bits[i]==Ls[i]%2); ok_even=sum(1 for i in range(nf,len(lanes)) if bits[i]==1-Ls[i]%2)
        print(n,qq,'pass match odd',ok_odd,'even',ok_even,'of',len(lanes)-nf)
        print('   fails (L,bit):',[(Ls[i],bits[i]) for i in range(nf)])
