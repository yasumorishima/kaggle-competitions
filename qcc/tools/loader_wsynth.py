# own code (12-10, kaggle-notes #42 restart): global synthesizer for the type-B ANGLE_k loaders (k = 0, 1, 5, 7, 11).
# Problem (#42): the loader is valid iff V (span of the bank slices, inside Z (x) F2^7) lies in T = span of P "lines"
# c (x) <mu, lam>; minimise P. Dual view: T = W^perp with W an n-dim subspace of V^perp (n = 7 nz - 2P).
# Method (no public code was run; ideas from reading the frontier circuits' structure and maoxin123 v4's text):
#   1. W builder ("hub" greedy): grow W one dual vector at a time; a vector f with zero column x (f in N_x) whose column y
#      lies in the current column space of W raises the deficiency e_x and e_y (e_s = n - rank of column s of W), so the
#      columns become low-rank and T = W^perp holds many lines (c in C_x cap C_y). Gain-2 greedy (standard basis) gives the
#      frontier structure (sum e = 2n) and P = 96 for k1/k5/k7 from scratch with the words unchanged.
#   2. Plane kernels (maoxin's 95): with cheap rows (one-body rows with |eig h1'| < 0.03, banks 0-8) a bank's slice may move by
#      delta (x) e_x on its cheap low positions; W is valid iff for every bank (W cap N_{E_b}) _|_ R_b. Take 3 low planes S_j,
#      G_j = duals vanishing on S_j and on the slices of the banks locked for S_j (dim 6 each), W = G_1+G_2+G_3 + greedy extras.
#   3. Lines in T are enumerated per 2-dim S (nullspace of [W a; W b]); the maximum set of independent lines is found exactly
#      (w.h.p.) by linear matroid parity (Lovasz: rank of sum x_i (a_i b_i^T + b_i a_i^T) over GF(2^16), loader_mparity.c).
# usage (kmx/base as in loader_lines.py; build loader_mparity.c first, path in $LOADER_MPARITY):
#   python3 -I loader_wsynth.py gate   <kmx> <base.npz> <k> <n> <seed>                 locked words, hub greedy -> P = (7nz-n)/2 ?
#   python3 -I loader_wsynth.py planes <kmx> <base.npz> <k> <n> <seed> <iters> <dims e.g. 6,6,6> <out_prefix>
#   python3 -I loader_wsynth.py real   <kmx> <base.npz> <k> <found.pkl>                  minimal cheap-row word changes per bank
# 12-10 later: LOADER_CHEAP restricts the cheap rows; loader_wreal.py realises the words (b5/b6 forbidden) and
#   loader_sched.py shows the 95 does not fit the original L1 schedule (needs a co-designed decoder window).
# results (12-10): gate k1/k5/k7 P=96 (n=18) every seed; planes P=95 for k7 (maoxin's 95), k1 and k5 (public 96 -> 95);
#   P=94 (k1/k7, n=22) and k11 93, k0 97 not reached (nu 40-52 / k0 nu = P-1).
import sys, random, itertools, collections, time, pickle, subprocess, os
import numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
import pickle, itertools, numpy as np
NX=7
class Span:
    def __init__(s): s.piv={}
    def red(s,v):
        while v:
            h=v.bit_length()-1; p=s.piv.get(h)
            if p is None: break
            v^=p
        return v
    def add(s,v):
        v=s.red(v)
        if v: s.piv[v.bit_length()-1]=v
        return v!=0
    def dim(s): return len(s.piv)
    def basis(s): return list(s.piv.values())
def vec35(c,s):  # 245-dim index 7*o + x-1
    v=0
    for o in range(35):
        if c>>o&1: v|=s<<(NX*o)
    return v
def setup(key, free=()):
    """key = (kmx_path, base_npz, k): the loader's lines (c, mu, lam) and bank slices from loader_lines.TypeB"""
    from loader_lines import TypeB
    M=TypeB(key[0], key[1], key[2], set()); lines=M.lines; sl=M.slices; NB=M.NB
    V35=[sl[b] for b in range(NB) if b not in free]
    # Z: span of output columns of all slices (and line c's)
    Zs=Span()
    for v in [sl[b] for b in range(NB)]:
        for x in range(NX):
            col=sum(((v>>(NX*o+x))&1)<<o for o in range(35)); Zs.add(col)
    for c,a,b in lines: Zs.add(c)
    Zb=Zs.basis(); nz=len(Zb)
    # coordinates: solve c = sum t_i Zb_i
    def coord(c):
        S=Span(); # tracking
        piv={}
        for i,z in enumerate(Zb): piv[z.bit_length()-1]=(z,1<<i)
        t=0
        # Zb from Span already reduced on leading bits; reduce
        while c:
            h=c.bit_length()-1
            if h not in piv: raise ValueError('c not in Z')
            z,m=piv[h]; c^=z; t^=m
        return t
    def vz(c,s):
        t=coord(c); v=0
        for i in range(nz):
            if t>>i&1: v|=s<<(NX*i)
        return v
    # V in Z coords: slice v (245) -> columns
    def conv(v):
        out=0
        for x in range(NX):
            col=sum(((v>>(NX*o+x))&1)<<o for o in range(35))
            t=coord(col)
            for i in range(nz):
                if t>>i&1: out|=1<<(NX*i+x)
        return out
    global NZ, ZB; NZ=nz; ZB=list(Zb)
    global SLZ; SLZ={b:conv(sl[b]) for b in range(NB)}
    Vs=Span(); [Vs.add(conv(v)) for v in V35]
    L=[(coord(c),a,b) for c,a,b in lines]
    return nz, Vs, L
def vz(t,s,nz=None):
    nz=nz or NZ; v=0
    for i in range(nz):
        if t>>i&1: v|=s<<(NX*i)
    return v
SUBS=[(a,b) for a in range(1,128) for b in range(a+1,128) if (a^b)>b]
def rref(A):
    A=(A%2).astype(np.uint8); m,n=A.shape; piv=[]; r=0
    for c in range(n):
        if r>=m: break
        nzr=np.nonzero(A[r:,c])[0]
        if len(nzr)==0: continue
        p=r+nzr[0]
        if p!=r: A[[r,p]]=A[[p,r]]
        rows=np.nonzero(A[:,c])[0]; A[rows[rows!=r]]^=A[r]; piv.append(c); r+=1
    return A[:r],piv
def null(A,n=None):
    if A.shape[0]==0: return np.eye(A.shape[1],dtype=np.uint8)
    m,n=A.shape; R,piv=rref(A); ps=set(piv); fr=[c for c in range(n) if c not in ps]; N=np.zeros((len(fr),n),np.uint8)
    for t,f in enumerate(fr):
        N[t,f]=1
        for i,p in enumerate(piv): N[t,p]=R[i,f]
    return N
def tobits(v,n): return np.array([(v>>j)&1 for j in range(n)],np.uint8)
def lines_in(Wmats):
    """Wmats: array (n,30,7) of dual vectors. returns dict S->(nullspace basis of c) for lines c(x)S in W^perp"""
    n=Wmats.shape[0]; out={}
    sv={s:tobits(s,7) for s in range(1,128)}
    Ws={s:(Wmats@sv[s])%2 for s in range(1,128)}   # (n,30)
    for a,b in SUBS:
        M=np.concatenate([Ws[a],Ws[b]])
        N=null(M)
        if len(N): out[(a,b)]=N
    return out
def all_lines(Hspan):
    Hb=np.array([tobits(v,7*NZ) for v in Hspan.basis()]); W=null(Hb).reshape(-1,NZ,7)
    ln=lines_in(W); out=[]
    for (a,b),N in ln.items():
        d=len(N)
        ys=range(1,1<<d) if d<=10 else [((1<<t)) for t in range(d)]+[random.getrandbits(d) or 1 for _ in range(1500)]
        for y in ys:
            cv=np.bitwise_xor.reduce(N[[t for t in range(d) if y>>t&1]],0)
            c=int(sum(int(x)<<i for i,x in enumerate(cv)))
            out.append((c,a,b))
    return out
def greedy_parity(base_vecs, cand, rng, target=None):
    S=Span(); [S.add(v) for v in base_vecs]
    cand=cand[:]; rng.shuffle(cand); chosen=[]
    for (c,a,b) in cand:
        u=vz(c,a); v=vz(c,b)
        r1=S.red(u)
        if not r1: continue
        S2=Span(); S2.piv=dict(S.piv); S2.add(u)
        if S2.red(v):
            S2.add(v); S=S2; chosen.append((c,a,b))
    return chosen, S
import subprocess, os
MP=os.environ.get('LOADER_MPARITY','/tmp/loader_mparity')  # gcc -O3 -march=native -o $LOADER_MPARITY loader_mparity.c
def coordinator(vecs):
    """basis vecs (independent ints) -> function mapping a vector in their span to coordinate int"""
    piv={}
    for i,v in enumerate(vecs):
        t=1<<i
        for h,(p,pt) in sorted(piv.items(),reverse=True):
            if v>>h&1: v^=p; t^=pt
        assert v
        h=v.bit_length()-1
        for hh in list(piv):
            p,pt=piv[hh]
            if p>>h&1: piv[hh]=(p^v,pt^t)
        piv[h]=(v,t)
    def co(x):
        t=0
        for h,(p,pt) in sorted(piv.items(),reverse=True):
            if x>>h&1: x^=p; t^=pt
        assert x==0
        return t
    return co
def mparity(Tbasis, cand, seed=1, find=True):
    co=coordinator(Tbasis); d=len(Tbasis)
    rows=[f'{d} {len(cand)} {seed}']
    for c,a,b in cand: rows.append(f'{co(vz(c,a)):x} {co(vz(c,b)):x}')
    out=subprocess.run([MP,'1' if find else '0'],input='\n'.join(rows)+'\n',capture_output=True,text=True).stdout.split('\n')
    nu=int(out[0].split()[1]); S=[cand[int(i)] for i in out[1].split()[1:]] if find else None
    return nu,S
def mparity_quot(Tbasis, cand, pts, seed=1, find=True):
    """lines in T modulo span(pts) (points = rank-1 products). Tbasis must contain pts first-independent"""
    B=list(pts); S=Span(); [S.add(p) for p in B]
    for v in Tbasis:
        if S.add(v): B.append(v)
    co=coordinator(B); d=len(B); k=len(pts)
    rows=[f'{d-k} {len(cand)} {seed}']
    for c,a,b in cand: rows.append(f'{co(vz(c,a))>>k:x} {co(vz(c,b))>>k:x}')
    out=subprocess.run([MP,'1' if find else '0'],input='\n'.join(rows)+'\n',capture_output=True,text=True).stdout.split('\n')
    nu=int(out[0].split()[1]); Sx=[cand[int(i)] for i in out[1].split()[1:]] if find else None
    return nu,Sx

# ---- W builder (hub greedy) ----
# own code (12-10, #42 restart): constructive W builder (hub structure) + line enumeration + greedy parity
def rk(M): return len(rref(M)[1]) if M.shape[0] else 0
def lnull(M):  # left null: rows a with a@M=0
    return null(M.T.copy())
class Prob:
    def __init__(s, Vs, basis):
        Vb=np.array([tobits(v,7*NZ) for v in Vs.basis()]); s.Vp=null(Vb)   # 59 x 210
        s.m=s.Vp.shape[0]; V3=s.Vp.reshape(s.m,NZ,7)
        s.basis=basis
        s.P=[(V3@tobits(b,7))%2 for b in basis]          # m x 30 : column (w applied to basis vector)
        s.N=[lnull(P) for P in s.P]                       # coef basis of N_x (29 x m)
def evalW(pr, Wc):
    """Wc: k x m coefficient rows. returns e list"""
    n=Wc.shape[0]
    return [n-rk((Wc@P)%2) for P in pr.P]
def build(pr, n, rng, prefer3=True):
    Wc=np.zeros((0,pr.m),np.uint8)
    while Wc.shape[0]<n:
        e=evalW(pr,Wc); opts=[]
        for x in range(7):
            # candidate a-space: f=a@N[x]
            NxP=[(pr.N[x]@P)%2 for P in pr.P]
            for ys in itertools.chain([()],[(y,) for y in range(7) if y!=x],
                                      (itertools.combinations([y for y in range(7) if y!=x],2) if prefer3 else [])):
                cons=[]
                for y in ys:
                    WP=(Wc@pr.P[y])%2; K=null(WP) if WP.shape[0] else np.eye(NZ,dtype=np.uint8)  # rows k with WP k=0
                    cons.append((NxP[y]@K.T)%2)   # 29 x (30-r)
                if cons:
                    C=np.concatenate(cons,1); A=lnull(C)
                else: A=np.eye(pr.N[x].shape[0],dtype=np.uint8)
                if len(A)==0: continue
                F=(A@pr.N[x])%2  # candidate f's (rows) span
                # need f not in W: check span F not inside W
                if Wc.shape[0] and rk(np.concatenate([Wc,F]))==Wc.shape[0]: continue
                gain=1+len(ys); bal=-sum(e[t] for t in (x,)+tuple(ys))
                opts.append((gain,bal,rng.random(),x,ys,F))
        opts.sort(key=lambda t:(-t[0],-t[1],t[2]))
        g,b,_,x,ys,F=opts[0]
        while True:
            co=np.array([rng.random()<0.5 for _ in range(F.shape[0])],np.uint8)
            f=(co@F)%2
            if f.any() and rk(np.concatenate([Wc,f[None]]))>Wc.shape[0]: break
        Wc=np.concatenate([Wc,f[None]])
    return Wc
def complete(pr, Wc, Vs, seeds=3):
    W=(Wc@pr.Vp)%2; Tsp=Span()
    for r in null(W): Tsp.add(int(sum(int(t)<<i for i,t in enumerate(r))))
    cand=all_lines(Tsp)
    nu,S=mparity(Tsp.basis(),cand,seeds,True)
    return Tsp.dim(), len(cand), (nu,S)

# ---- cheap-row (free bank) model ----
# own code (12-10, #42 restart): free-bank (cheap-row) model. Bank b with cheap low positions E_b may change its slice by
# sum_{e in E_b} delta_e (x) e; valid iff for every bank b: (W cap N_{E_b}) _|_ R_b  (N_E = duals vanishing on columns E).
CHEAP=[7,14,23,25,27,30,37,38,39,42,46,52,55,62,63,71]
if os.environ.get('LOADER_CHEAP'): CHEAP=[int(t) for t in os.environ['LOADER_CHEAP'].split(',')]   # 12-10: e.g. 7,14,23,39,55,62,71 (|lambda|<=0.0028)
def cheap_E(rows=CHEAP):
    E={}
    for r in rows:
        b,x=r>>3,r&7
        E.setdefault(b,[]).append(127 if x==0 else 1<<(x-1))
    return E
class FB:
    def __init__(s,key,rows=CHEAP):
        global NZ
        s.nz,s.Vall,s.L=setup(key); s.NZ=NZ; s.D=7*s.NZ
        s.R=dict(SLZ); s.E=cheap_E(rows)
        s.locked=[b for b in s.R if b not in s.E]
        Vl=Span(); [Vl.add(s.R[b]) for b in s.locked]; s.VL=Vl
        Vb=np.array([tobits(v,s.D) for v in Vl.basis()]); s.VLp=null(Vb)    # duals vanishing on locked slices (rows, D bits)
        s.Rb={b:tobits(s.R[b],s.D) for b in s.R}
    def colmat(s,Wrows,e):   # Wrows: k x D -> k x NZ  (w applied to low vector e)
        return (Wrows.reshape(-1,s.NZ,7)@tobits(e,7))%2
    def NE(s,Wrows,Es):     # subspace of W vanishing on all columns in Es
        if Wrows.shape[0]==0: return Wrows
        M=np.concatenate([s.colmat(Wrows,e) for e in Es],1)
        A=lnull(M); return (A@Wrows)%2 if len(A) else np.zeros((0,s.D),np.uint8)
    def valid(s,Wrows):
        bad=0
        for b,Es in s.E.items():
            F=s.NE(Wrows,Es)
            if len(F) and ((F@s.Rb[b])%2).any(): bad+=1
        # locked
        for b in s.locked:
            if ((Wrows@s.Rb[b])%2).any(): bad+=1
        return bad
    def plane_G(s,S,dim=None,rng=None):
        a,b=S[0],S[1]
        cons=[]
        for z in range(s.NZ):
            for e in (a,b): cons.append(tobits(vz(1<<z,e,s.NZ),s.D))
        for bk in s.R:
            Es=s.E.get(bk)
            if Es is None or all(e in S for e in Es): cons.append(s.Rb[bk])
        G=null(np.array(cons))
        if dim is not None and G.shape[0]>dim:
            while True:
                Rm=np.array([[rng.random()<0.5 for _ in range(G.shape[0])] for _ in range(dim)],np.uint8)
                if rk(Rm)==dim: break
            G=(Rm@G)%2
        return G
def lines_T(fb,Wrows):
    Tsp=Span()
    for r in null(Wrows): Tsp.add(int(sum(int(t)<<i for i,t in enumerate(r))))
    cand=all_lines(Tsp); nu,S=mparity(Tsp.basis(),cand,1,True)
    return Tsp, cand, nu, S

# ---- plane-kernel search ----
class PrL:  # Prob-like over a given dual basis
    def __init__(s, fb, hubs):
        s.Vp=fb.VLp; s.m=s.Vp.shape[0]; V3=s.Vp.reshape(s.m,fb.NZ,7)
        s.P=[(V3@tobits(h,7))%2 for h in hubs]; s.N=[lnull(P) for P in s.P]
def coefs(pr,Wrows):
    R_,piv=rref(pr.Vp.copy())
    Rr,pv=rref(np.concatenate([pr.Vp[:,piv].T,Wrows[:,piv].T],1)); m=pr.m
    Wc=Rr[:m,m:].T%2; assert ((Wc@pr.Vp)%2==Wrows).all(); return Wc
def extend_valid(fb,pr,Wc,n,rng,samples=6):
    H=len(pr.P); NxP={x:[(pr.N[x]@P)%2 for P in pr.P] for x in range(H)}
    while Wc.shape[0]<n:
        e=evalW(pr,Wc); E=sum(e); opts=[]
        Ks=[null((Wc@pr.P[y])%2) for y in range(H)]
        for x in range(H):
            for sz in (2,1,0):
                for ys in itertools.combinations([y for y in range(H) if y!=x],sz):
                    if ys: A=lnull(np.concatenate([(NxP[x][y]@Ks[y].T)%2 for y in ys],1))
                    else: A=np.eye(pr.N[x].shape[0],dtype=np.uint8)
                    if len(A)==0: continue
                    F=(A@pr.N[x])%2
                    for t in range(samples):
                        co=np.array([rng.random()<0.5 for _ in range(F.shape[0])],np.uint8); f=(co@F)%2
                        if not f.any(): continue
                        W2=np.concatenate([Wc,f[None]])
                        if rk(W2)==Wc.shape[0]: continue
                        g=sum(evalW(pr,W2))-E; opts.append((g+1e-3*rng.random(),W2))
        opts.sort(key=lambda t:-t[0]); ok=False
        for g,W2 in opts[:40]:
            if fb.valid((W2@pr.Vp)%2)==0: Wc=W2; ok=True; break
        if not ok: return None
    return Wc
def attempt(fb,planes,dims,n,rng):
    Gs=[fb.plane_G(S,d,rng) for S,d in zip(planes,dims)]
    W=np.concatenate(Gs); R_,piv=rref(W.copy()); W=R_
    if W.shape[0]>n: return None
    if fb.valid(W): return ('invalid0',)
    hubs=[s for S in planes for s in S]; pr=PrL(fb,hubs)
    Wc=coefs(pr,W); Wc=extend_valid(fb,pr,Wc,n,rng)
    if Wc is None: return ('noext',)
    Wr=(Wc@pr.Vp)%2
    Tsp,cand,nu,S=lines_T(fb,Wr)
    return (nu,Tsp.dim(),len(cand),evalW(pr,Wc),Wr,S)

def realize(fbm, Wr):
    rows=[]
    for b,Es in sorted(fbm.E.items()):
        rhs=(Wr@fbm.Rb[b])%2
        if not rhs.any(): continue
        best=None
        for sz in range(1,len(Es)+1):
            for sub in itertools.combinations(Es,sz):
                M=np.concatenate([fbm.colmat(Wr,e) for e in sub],1)
                A=np.concatenate([M,rhs[:,None]],1); R_,piv=rref(A.copy())
                if M.shape[1] in piv: continue
                d=np.zeros(M.shape[1],np.uint8)
                for i,p in enumerate(piv): d[p]=R_[i,-1]
                best=(sub,d); break
            if best: break
        assert best, ('unrealizable bank', b)
        sub,d=best
        for t,e in enumerate(sub):
            dz=d[t*NZ:(t+1)*NZ]; D35=0
            for i in range(NZ):
                if dz[i]: D35^=ZB[i]
            rows.append((b, e.bit_length(), 8*b+e.bit_length(), D35))
    return rows
if __name__=='__main__':
    mode=sys.argv[1]; key=(sys.argv[2],sys.argv[3],int(sys.argv[4]))
    if mode=='gate':
        n,seed=int(sys.argv[5]),int(sys.argv[6]); nz,Vs,L=setup(key); rng=random.Random(seed)
        pr=Prob(Vs,[1<<i for i in range(7)]); Wc=build(pr,n,rng); dT,nl,(nb,ch)=complete(pr,Wc,Vs)
        print('k',key[2],'n',n,'e',evalW(pr,Wc),'dimT',dT,'lines',nl,'nu',nb,'P' if dT==2*nb else 'deficit',nb if dT==2*nb else dT-2*nb)
    elif mode=='planes':
        n,seed,its=int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]); dl=[int(t) for t in sys.argv[8].split(',')]; out=sys.argv[9]
        fbm=FB(key); rng=random.Random(seed); npl=len(dl)
        good=[(a,b,a^b) for a,b in SUBS if sum(1 for bk,Es in fbm.E.items() if not all(e in (a,b,a^b) for e in Es))>=min(dl)+1]
        for it in range(its):
            while True:
                planes=rng.sample(good,npl)
                if rk(np.array([tobits(s,7) for S in planes for s in S[:2]]))==min(7,2*npl): break
            dims=[min(fbm.plane_G(S).shape[0],d) for S,d in zip(planes,dl)]
            r=attempt(fbm,planes,dims,n,rng)
            if r is None or len(r)==1: print(it,planes,dims,r,flush=True); continue
            nu,dT,nc,e,Wr,S=r; print(it,planes,dims,'nu',nu,'dimT',dT,'lines',nc,flush=True)
            if dT==2*nu: print('FOUND P=',nu,flush=True); pickle.dump((key,planes,Wr,S,CHEAP),open(f'{out}_{key[2]}_{nu}_{seed}_{it}.pkl','wb'))
    elif mode=='real':
        T=pickle.load(open(sys.argv[5],'rb')); key2,planes,Wr,S=T[:4]; fbm=FB(key,T[4] if len(T)>4 else CHEAP)
        rows=realize(fbm,Wr); print('rows changed',len(rows),[(r[2],bin(r[3]).count('1')) for r in rows])
