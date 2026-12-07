# own code (12-07, kaggle-notes #23): driver for loader_direct.c (direct type-B loader solver, not started from a frontier
# planting). prepare() writes the C input (images of e_o (x) e_c in Full/V and the rank-2 families of V); check() confirms
# a solution JSON with the loader_tdec model: elements independent (dim = 2r) and V inside their span (deficit 0).
# usage: python3 -I loader_direct.py prep <angle_k.kmx> <base.npz> <k> <target_waste> <rmax> <out.txt> [start.json drop]
#        python3 -I loader_direct.py check <angle_k.kmx> <base.npz> <k> <sol.json>
import sys, json
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_tdec import setup, products_of, el, span_of, Span

def families(V, cap=1500):
    base = [[V.fred(el(1 << o, 1 << c)) for c in range(7)] for o in range(35)]
    imgs = {q: [0] * 35 for q in range(1, 128)}
    for q in range(1, 128):
        for o in range(35):
            v = 0
            for c in range(7):
                if q >> c & 1: v ^= base[o][c]
            imgs[q][o] = v
    fam = []
    for a in range(1, 128):
        for b in range(a + 1, 128):
            s = Span(); ker = []
            for i, v in enumerate(imgs[a] + imgs[b]):
                r, t = s.red(v, 1 << i, True)
                if r: s.piv[r.bit_length() - 1] = (r, t)
                else: ker.append((t & ((1 << 35) - 1), t >> 35))
            if len(ker) >= 2: fam.append((len(ker), a, b, ker))
    fam.sort(key=lambda f: -f[0])
    return fam[:cap]

def prepare(kmx, base, k, target, rmax, start=None, drop=0):
    X, R, G, V = setup(kmx, base, k)
    free = [i for i in range(245) if i not in V.piv]; assert len(free) == 94
    def coord(e):
        r = V.fred(e); c = 0
        for t, i in enumerate(free):
            if r >> i & 1: c |= 1 << t
        return c
    fam = families(V)
    start = start or []
    lines = [f'{target} {rmax} {len(fam)} {len(start)} {drop} {k}']
    for o in range(35):
        for c in range(7): lines.append(f'{o} {c} {coord(el(1 << o, 1 << c)):x}')
    for d, a, b, ker in fam:
        lines.append(f'{a} {b} {min(d, 8)} ' + ' '.join(f'{z1:x} {z2:x}' for z1, z2 in ker[:8]))
    for z, a, b in start: lines.append(f'{z:x} {a} {b}')
    return '\n'.join(lines) + '\n', len(products_of(X, G)), len(fam)

def check(kmx, base, k, sol):
    X, R, G, V = setup(kmx, base, k)
    P = [tuple(p) for p in sol['products']]
    S = span_of([e for z, a, b in P for e in (el(z, a), el(z, b))])
    missing = sum(1 for h, (v, c) in V.piv.items() if not S.has(v))
    Vin = S.copy(); dV = sum(Vin.add(v) for h, (v, c) in V.piv.items())
    return dict(r=len(P), span=S.dim(), independent=S.dim() == 2 * len(P), deficit=dV, ok=dV == 0 and S.dim() == 2 * len(P))

if __name__ == '__main__':
    if sys.argv[1] == 'prep':
        st = json.load(open(sys.argv[8]))['products'] if len(sys.argv) > 8 else None
        txt, nfront, nf = prepare(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]),
                                  [tuple(p) for p in st] if st else None, int(sys.argv[9]) if len(sys.argv) > 9 else 0)
        open(sys.argv[7], 'w').write(txt); print('frontier products', nfront, 'families', nf)
    else:
        print(check(sys.argv[2], sys.argv[3], int(sys.argv[4]), json.load(open(sys.argv[5]))))
