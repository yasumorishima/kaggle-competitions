# own harness (kit Simulator only): S1+S2 on every x.  f2.kmb: rem/d in the S2 register (layout from the builder),
# q in x[12:22], flags = s, every other qubit 0.  rt2.kmb: x restored, scratch clean.
import sys, math, json, numpy as np
sys.path[:0]=['dl/kickmix']
import kickmix as km
K=int(sys.argv[1]); MAXX=3133452; B=4096
def bits(v,w): return ((v[:,None]>>np.arange(w,dtype=np.uint64))&np.uint64(1)).astype(bool).T
def val(b):
    b=b.T; return (b.astype(np.int64)<<np.arange(b.shape[1],dtype=np.int64)).sum(1)
lay=json.load(open('inplace/f2.kmb.layout.json'))
for name in ('f2','rt2'):
    c=km.Circuit.from_file(f'inplace/{name}.kmb',format='kmb')
    xr=km.array([km.q(i) for i in range(22)])
    sim=km.Simulator(batch_size=B,debug_print=False,counting_operations=True,seed=1)
    bad=0; n=0
    for st in range(1,MAXX+1,B):
        xs=np.arange(st,st+B,dtype=np.uint64); xs[xs>MAXX]=MAXX
        sim.clear_for_shot(); sim.write_across_shots(xr,bits(xs,22)); sim.do(c)
        allq=sim.read_across_shots(km.array([km.q(i) for i in range(c.num_qubits)]))
        if name=='f2':
            bl=np.floor(np.log2(xs.astype(np.float64))).astype(np.int64); s=(21-bl)//2
            M=(xs.astype(np.int64)<<(2*s)); q=np.array([math.isqrt(int(m)) for m in M]); r=M-q*q
            Rv=val(allq[lay]); rem=Rv&((1<<11)-1); d=Rv>>11
            bad+=int((rem!=((r<<K)%q)).sum()+(d!=((r<<K)//q)).sum())
            bad+=int((val(allq[12:22])!=q-1024).sum()+(val(allq[22:26])!=s).sum())
            used=set(lay)|set(range(12,26))
            rest=[i for i in range(c.num_qubits) if i not in used]
            bad+=int(allq[rest].any(0).sum())
        else:
            bad+=int((val(allq[:22]).astype(np.uint64)!=xs).sum()+allq[22:].any(0).sum())
        n+=B
    print(name,'shots',n,'mismatches',bad,'Toffoli/shot %.2f'%(sim.operation_statistics().num_toffoli_like/n),'Q',c.num_qubits)
