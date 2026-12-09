# own code (12-10, kaggle-notes #42): check a co-designed L1 window schedule (loader_wdesign.py output).
#  - replays births / removals (with the CX re-basing) on bank values; at most 81 bank L1 alive (+ x0x1x2 = 82 qubits)
#  - every product: both factors' bank parts alpha_i, beta_i in span(Lin + alive)   (the #42 window criterion)
#  - every removal: the measured value lies in Quad(Lin + remaining)  (CZ/Z phase fix exists)
#  - teardown: the final window has a quadratic chain basis from Lin + anchors (so it can be measured away)
# usage: python3 -I loader_wcheck.py <fac_k.pkl> <design.pkl>
import sys, pickle
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_wdesign import LIN, span_of, intersect, tov, lift
def quad(vs): return span_of(vs + [a & b for i, a in enumerate(vs) for b in vs[i + 1:]])
def closure(Wvecs, start):
    W = span_of(Wvecs); V = list(start); order = []
    while True:
        Q = quad(V); I = intersect(Q, [p[0] for p in W.piv.values()])
        S = span_of(V); new = [x for x in I if not S.has(x)]
        if not new: return span_of(V).dim(), W.dim()
        for x in new:
            if not S.has(x): S.add(x); V.append(x)
if __name__ == '__main__':
    R = pickle.load(open(sys.argv[1], 'rb')); D = pickle.load(open(sys.argv[2], 'rb'))
    P = [(lift(tov(R['alpha'][i])), lift(tov(R['beta'][i]))) for i in range(len(R['S']))]
    alive = {}; done = set(); bad_rm = 0; maxa = 0; nb = 0
    for e in D['ev']:
        if e[0] == 'birth':
            _, q, u, v, h, d = e; W = span_of(LIN + list(alive.values()))
            assert W.has(u) and W.has(v) and W.has(h) and (u & v) ^ h == d; alive[q] = d; nb += 1
        elif e[0] == 'remove':
            _, q, v0, cx = e
            for (a, b) in cx: alive[b] ^= alive[a]
            assert alive[q] == v0; del alive[q]
            if not quad(LIN + list(alive.values())).has(v0): bad_rm += 1
        else:
            i = e[1]; W = span_of(LIN + list(alive.values()))
            assert W.has(P[i][0]) and W.has(P[i][1]), ('product not in window', i); done.add(i)
        maxa = max(maxa, len(alive))
    anchors = D.get('anchors') or [e[5] for e in D['ev'] if e[0] == 'birth'][:D['na']]
    cl = closure(LIN + list(alive.values()), LIN + anchors)
    print(f'births {nb}  max alive {maxa} (+1 x0x1x2)  products in window {len(done)}/{len(P)}  removals failing phase fix {bad_rm}  teardown closure {cl[0]}/{cl[1]}')
