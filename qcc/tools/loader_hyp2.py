# own code (12-07, kaggle-notes #23): driver for loader_hyp2.c (hyperplane search with a rank objective) on a type-B loader.
# H = V + the first m0 frontier products; the pool = all zero-waste pairs in H (loader_tdec.py). Writes the C input,
# runs the C search on several cores, and tries to complete a parity basis inside every hyperplane found.
# usage: python3 -I loader_hyp2.py <angle_k.kmx> <base.npz> <k> <m0> <iters_per_worker> <workers> <outdir>
import sys, os, json, random, subprocess
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_tdec import setup, products_of, state_eval, el, span_of, local_search, Span

def main():
    path, base, k, m0, iters, nw, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
    os.makedirs(out, exist_ok=True)
    X, R, G, V = setup(path, base, k); prods = products_of(X, G); rng = random.Random(k)
    planted = list(prods[:m0])
    H, pool, d = state_eval(V, [e for z, a, b in planted for e in (el(z, a), el(z, b))], rng)
    pool = list(dict.fromkeys(pool + [p for p in prods if all(H.has(el(p[0], q)) for q in (p[1], p[2]))]))
    w = H.dim() - V.dim()
    print(f'k {k} m0 {m0} dimH {H.dim()} waste {w} deficit {d} pool {len(pool)}', flush=True)
    Q = Span(); Qb = []
    for z, a, b in pool:
        for e in (el(z, a), el(z, b)):
            r = V.fred(e)
            if Q.add(r): Qb.append(r)
    assert len(Qb) == w, (len(Qb), w)
    Qc = Span(); [Qc.add(v, 1 << i) for i, v in enumerate(Qb)]
    def coord(e):
        r, c = Qc.fred(V.fred(e), 0, True); assert r == 0; return c
    M = (1 << 64) - 1
    lines = [f'{len(pool)} {w} {H.dim()}']
    for z, a, b in pool:
        e1, e2 = el(z, a), el(z, b)
        lines.append(f'{coord(e1):x} {coord(e2):x} ' + ' '.join(f'{(e >> (64 * t)) & M:x}' for e in (e1, e2) for t in range(4)))
    inp = os.path.join(out, f'in{k}.txt'); open(inp, 'w').write('\n'.join(lines) + '\n')
    exe = os.path.join(out, 'loader_hyp2')
    if not os.path.exists(exe): subprocess.run(['gcc', '-O2', '-o', exe, '/home/user/kaggle-competitions/qcc/tools/loader_hyp2.c'], check=True)
    procs = [subprocess.Popen([exe, str(iters), str(1000 * k + s)], stdin=open(inp), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) for s in range(nw)]
    res = [p.communicate()[0] for p in procs]
    best = []; full = set()
    for txt in res:
        for l in txt.split('\n'):
            t = l.split()
            if not t: continue
            if t[0] == 'BEST': best.append((int(t[2]), int(t[3]), t[1]))
            else: full.add(int(t[0], 16))
    best.sort(reverse=True)
    print(f'  best rank per worker (target {H.dim()-1}):', [(r, c) for r, c, f in best], flush=True)
    par = lambda x: bin(x).count('1') & 1
    PU = [(coord(el(z, a)), coord(el(z, b))) for z, a, b in pool]
    for f in list(full)[:50]:
        inside = [pool[i] for i in range(len(pool)) if not par(f & PU[i][0]) and not par(f & PU[i][1])]
        for rep in range(4):
            ch, dd = local_search(H, [], inside, rng, H.dim() - 1, iters=3000)
            print(f'   f {f:x}: inside {len(inside)} pairs, parity basis attempt {rep}: {dd}/{H.dim()-1} with {len(ch)} pairs', flush=True)
            if dd == H.dim() - 1:
                S = span_of([e for z, a, b in ch for e in (el(z, a), el(z, b))])
                assert all(S.has(v) for h, (v, c) in V.piv.items())
                fn = os.path.join(out, f'sol_k{k}_r{len(ch)}.json')
                json.dump({'k': k, 'products': [[int(z), int(a), int(b)] for z, a, b in ch]}, open(fn, 'w'))
                print(f'  FOUND r = {len(ch)} (frontier {len(prods)}) -> {fn}', flush=True); return
    print('  no hyperplane closed')

if __name__ == '__main__':
    main()
