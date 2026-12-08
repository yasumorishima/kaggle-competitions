# Is f24 (q24 at its HMR, line 24563) a degree-<deg> polynomial of the live qubits at later lines? (to replace the 7 conditional T of the b2124 repair by one CCZ). 12-08.
import pickle, numpy as np, sys, itertools
out, bm = pickle.load(open(sys.argv[1],'rb'))
deg = int(sys.argv[2]); ns = int(sys.argv[3]); times = sorted(out) if sys.argv[4]=='all' else [int(x) for x in sys.argv[4].split(',')]
f = out[24563][24]
keep = np.flatnonzero(bm==1)
rng = np.random.default_rng(0); sel = keep[rng.permutation(len(keep))[:ns]]
def solve(A, f, deg):
    V = [i for i in range(A.shape[0]) if 0 < A[i][sel].mean() < 1]
    mons = [()]
    for d in range(1, deg+1): mons += list(itertools.combinations(V, d))
    M = np.empty((len(sel), len(mons)+1), np.uint8)
    for j,m in enumerate(mons):
        v = np.ones(len(sel), np.uint8)
        for i in m: v &= A[i][sel]
        M[:,j]=v
    M[:,-1]=f[sel]
    Aug = np.packbits(M, axis=1, bitorder='little'); k=len(mons); r=0; piv=[]
    gb = lambda R,c: (R[:, c>>3] >> (c&7)) & 1
    for c in range(k):
        nz = np.flatnonzero(gb(Aug[r:], c))
        if not len(nz): continue
        p = r+nz[0]; Aug[[r,p]] = Aug[[p,r]]
        hit = np.flatnonzero(gb(Aug,c)); hit=hit[hit!=r]; Aug[hit]^=Aug[r]; piv.append(c); r+=1
        if r==len(sel): break
    rhs = gb(Aug,k); inc = int(rhs[r:].sum())
    used=None
    if inc==0:
        cc=np.zeros(k,np.uint8)
        for i,pc in enumerate(piv): cc[pc]=rhs[i]
        used=[mons[i] for i in range(k) if cc[i]]
    return len(V), inc, used
for t in times:
    nv, inc, used = solve(out[t], f, deg)
    msg = '' if used is None else 'FIT deg-counts %s cubic %s' % ({d:sum(1 for m in used if len(m)==d) for d in range(deg+1)}, [m for m in used if len(m)==3])
    print(t, 'vars', nv, 'incons', inc, msg, flush=True)
