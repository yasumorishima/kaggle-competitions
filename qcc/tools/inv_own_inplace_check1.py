# own harness (uses only the kit's Simulator): step 1 on its own, every x in 1..3,133,452.
#  fwd.kmb: after norm + sqrt, x[0:12] must be r and x[12:22] q_0..q_9, with M = x<<2s, q = isqrt(M), r = M - q^2.
#  rt.kmb : x restored and every other qubit back to 0.
import sys, math, numpy as np
sys.path[:0]=['dl/kickmix']
import kickmix as km
MAXX=3133452; B=4096
def bits(v,w): return ((v[:,None]>>np.arange(w,dtype=np.uint64))&np.uint64(1)).astype(bool)
def val(b):
    b=b.T; return (b.astype(np.uint64)<<np.arange(b.shape[1],dtype=np.uint64)).sum(1)
for name in ('fwd','rt'):
    c=km.Circuit.from_file(f'inplace/{name}.kmb',format='kmb')
    xr=km.array([km.q(i) for i in range(22)]); others=km.array([km.q(i) for i in range(22,c.num_qubits)])
    sim=km.Simulator(batch_size=B,debug_print=False,counting_operations=True,seed=1)
    bad=0; n=0
    for st in range(1,MAXX+1,B):
        xs=np.arange(st,st+B,dtype=np.uint64); xs[xs>MAXX]=MAXX
        sim.clear_for_shot(); sim.write_across_shots(xr,bits(xs,22).T); sim.do(c)
        out=val(sim.read_across_shots(xr))
        if name=='fwd':
            bl=np.floor(np.log2(xs.astype(np.float64))).astype(np.int64); s=(21-bl)//2
            M=(xs.astype(np.int64)<<(2*s)); q=np.array([math.isqrt(int(m)) for m in M]); r=M-q*q
            exp=r+((q-1024)<<12)
            bad+=int((out.astype(np.int64)!=exp).sum())
            # flags must hold s (4 bits) on qubits 22..25
            fl=val(sim.read_across_shots(km.array([km.q(i) for i in range(22,26)])))
            bad+=int((fl.astype(np.int64)!=s).sum())
            rest=sim.read_across_shots(km.array([km.q(i) for i in range(26,c.num_qubits)])).any(0)
            bad+=int(rest.sum())
        else:
            bad+=int((out!=xs).sum()); bad+=int(sim.read_across_shots(others).any(0).sum())
        n+=B
    st_=sim.operation_statistics()
    print(name,'shots',n,'mismatches',bad,'mean Toffoli/shot %.2f'%(st_.num_toffoli_like/n),'Q',c.num_qubits)
