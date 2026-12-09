# own code (12-10, kaggle-notes #42): can a new type-B product set (loader_wsynth.py solution + loader_wreal.py rows)
# be written on the original loader's L1 schedule? At each original L2 CCX the factors must be XORs of what is alive:
# the non-word qubits' lane values (11 selection + <= 82 workspace) + the 5 static word combos b5^b6 + constant.
# Replays the circuit on lanes, takes that span at every L2 slot, and tests the new factors alpha_i(b)+la_i(x),
# beta_i(b)+mu_i(x) (bank parts solved per bank from the modified slices; lanes of the partial last bank masked).
# usage: python3 -I loader_sched.py <k> <found.pkl> <score.pkl>   (kmx/a<k>.kmx and base_c12b.npz in the cwd)
# result (12-10, k1 on maoxin123 v4's angle_k_1): slot spans are 99-dim (of 161); original factors 96/96 fit their
#   slot; the new 95 products 0/95 (not even one factor fits any slot; decoder supports 98-120 of 144).
#   -> the 95 cannot be written by copying L1 + uncompute; the W synthesis must be co-designed with a decoder window.
# does a new 95-product solution fit the original loader's L1 schedule? (alive decoders at a CCX time)
import sys, pickle, numpy as np
sys.path.insert(0,'/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import load, Span
import loader_wsynth as ws
from trace import parse
k=int(sys.argv[1]); kmx=f'kmx/a{k}.kmx'
X=load(kmx,'base_c12b.npz',k); A=X['A']; NB=A//8; ref=NB-1; L=X['L']
B=np.load('base_c12b.npz')['words']
dl=np.zeros((A,5),np.int64) if k==0 else B[:,5*k:5*k+5]^B[:,5*k-5:5*k]
sel=X['basis0'][1:12]; words=X['basis0'][12:]
st=[words[7*j+5]^words[7*j+6] for j in range(5)]
# --- original schedule: alive L1 outputs at each L2 CCX, by replaying the circuit on lanes
ops=parse(kmx); regs={}
nq=1+max(int(a[1:]) for o,AA,c in ops for a in AA if a.startswith('q'))
# feature basis with tags
MASK=((1<<(NB*8))-1)|(((1<<(NB*8))-1)<<A)
F=Span(); tags=[]
def addf(v,t):
    v&=MASK
    if F.add(v,1<<len(tags)): tags.append(t)
    else: tags.append(None)
addf(X['FULL'],'c')
for i,v in enumerate(sel): addf(v,('s',i))
for j,v in enumerate(st): addf(v,('w',j))
for i,a in enumerate(X['l1']): addf(a[2],('d',i))
print('feature dim',F.dim(),'tags',len(tags))
def support(v):
    v&=MASK
    r,c=F.red(v,0,True); assert r==0,'not in span'
    # full reduction to get coefficient set
    r,c=F.fred(v,0,True); assert r==0
    return [tags[i] for i in range(len(tags)) if c>>i&1]
# replay: lifetimes of L1 ancillas: computed at L1 CCX index, dead at HMR of that qubit
l1set=set((a[0],a[1],a[2]) for a in X['l1'])
alive={}; life=[]; t=0; cur={}  # qubit -> l1 index
q=[0]*nq
# reuse load's simulation to map CCX order -> qubit: re-simulate quickly
import numpy as np
qsel=None
ccx_i=0; l1_i=0; events=[]
for idx,(op,AA,c) in enumerate(ops):
    if op=='CCX':
        tq=int(AA[2][1:]); a=X['ands'][ccx_i]; ccx_i+=1
        if a[3]: cur[tq]=l1_i; events.append(('on',idx,l1_i)); l1_i+=1
        else: events.append(('l2',idx,frozenset(cur.values())))
    elif op=='HMR':
        tq=int(AA[0][1:])
        if tq in cur: events.append(('off',idx,cur.pop(tq)))
slots=[e[2] for e in events if e[0]=='l2']
print('original L2 slots',len(slots),'alive L1 at slots: min/mean/max',min(map(len,slots)),np.mean([len(s) for s in slots]),max(map(len,slots)))
# original factors: support check
ok=0
for (x,y,g,_) in X['l2']:
    pass
# --- new solution
f,sc=sys.argv[2],sys.argv[3]
T=pickle.load(open(f,'rb')); key,planes,Wr,S=T[:4]; rows=T[4]
res=pickle.load(open(sc,'rb'))[f]; kk,chg,tot=res
fbm=ws.FB(key,rows)
# modified normalized slices in Z coords: R_b + delta(x)e for changed rows
Rz=dict(ws.SLZ)
co=ws.coordinator(ws.ZB) if False else None
def zc(c35):
    # coordinates of a 35-bit column in ZB
    piv={}
    for i,z in enumerate(ws.ZB): piv[z.bit_length()-1]=(z,1<<i)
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
    r,cf=G.fred(Rz[b],0,True); assert r==0,('bank not covered',b)
    for i in range(len(S)):
        alpha[i,b]=cf>>(2*i)&1; beta[i,b]=cf>>(2*i+1)&1
# factor lane vectors (forward lanes then reverse lanes identical): x-factor alpha(b)+la(x) pairs with mu line part
def lanevec(bankf,low7):
    bits=np.zeros(A,np.uint8)
    for a_ in range(A):
        b_,x_=a_>>3,a_&7
        if b_>=NB: continue
        bits[a_]=bankf[b_]^(((low7>>(x_-1))&1) if x_ else 0)
    v=X['vec'](np.concatenate([bits,bits])); return v
need=[]; fails=0
for i,(c,a,bb) in enumerate(S):
    # gens: vz(c,a) coef alpha -> alpha(b)*a(x) means x-factor bank part alpha pairs with y-factor low part a
    fx=lanevec(alpha[i],bb); fy=lanevec(beta[i],a)
    try: sx=support(fx); sy=support(fy)
    except AssertionError as e: print('product',i,'factor not in feature span',e); fails+=1; continue
    dx={t[1] for t in sx if t and t[0]=='d'}; dy={t[1] for t in sy if t and t[0]=='d'}
    need.append(dx|dy)
print('new products: decoder support sizes',sorted(len(s) for s in need))
fit=[sum(1 for sl in slots if s<=sl) for s in need]
print('new products fitting some original slot:',sum(1 for x in fit if x),'of',len(need))
# sanity: original products
on=[]
for (x,y,g,_) in X['l2']:
    try:
        sx=support(x); sy=support(y)
        on.append({t[1] for t in sx+sy if t and t[0]=='d'})
    except AssertionError: on.append(None)
print('original factors in feature span',sum(1 for s in on if s is not None),'support sizes',sorted(len(s) for s in on if s is not None)[:5],'...',sorted(len(s) for s in on if s is not None)[-5:])
print('original products fitting their own slot',sum(1 for s,sl in zip(on,slots) if s is not None and s<=sl))
on_ev=[e for e in events if e[0]!='l2']; print('first events',[(e[0],e[2]) for e in events[:6]],'n on before first l2',next(i for i,e in enumerate(events) if e[0]=='l2'))
# proper test: span of actual (non-word) qubit values + static combos + const at each L2 CCX
wq=set(qq for w in X['wregs'] for qq in w)
B0=np.load('base_c12b.npz')['words'].astype(np.int64); J=5
def batch(kk): return np.zeros((A,J),np.int64) if kk<0 else B0[:,J*kk:J*kk+J]
init=np.concatenate([batch(k-1),batch(k)]); addr=np.tile(np.arange(A),2); FULL=X['FULL']; vec=X['vec']
qv=[0]*nq
for i,qq in enumerate(X['sel']): qv[qq]=vec((addr>>i)&1)
for j in range(J):
    for i,qq in enumerate(X['wregs'][j]): qv[qq]=vec((init[:,j]>>i)&1)
spans=[]
for op,AA,c in ops:
    if op=='CX': x,y=(int(s[1:]) for s in AA); qv[y]^=qv[x]
    elif op=='X': qv[int(AA[0][1:])]^=FULL
    elif op=='CCX':
        x,y,t=(int(s[1:]) for s in AA)
        if t in wq:
            Sp=Span(); Sp.add(FULL&MASK); [Sp.add(v&MASK) for v in st]
            for qq in range(nq):
                if qq not in wq and qv[qq]: Sp.add(qv[qq]&MASK)
            spans.append((Sp,qv[x]&MASK,qv[y]&MASK))
        qv[t]^=qv[x]&qv[y]
    elif op=='HMR': qv[int(AA[0][1:])]=0
print('slot span dims min/max',min(s[0].dim() for s in spans),max(s[0].dim() for s in spans))
print('original factors in their slot span',sum(1 for Sp,a,b in spans if Sp.has(a) and Sp.has(b)))
newf=[]
for i,(c,a,bb) in enumerate(S):
    newf.append((lanevec(alpha[i],bb)&MASK,lanevec(beta[i],a)&MASK))
cnt=[sum(1 for Sp,_,_ in spans if Sp.has(fx) and Sp.has(fy)) for fx,fy in newf]
one=[sum(1 for Sp,_,_ in spans if Sp.has(fx) or Sp.has(fy)) for fx,fy in newf]
print('new products whose both factors fit some slot',sum(1 for x in cnt if x),'; with at least one factor fitting',sum(1 for x in one if x))
