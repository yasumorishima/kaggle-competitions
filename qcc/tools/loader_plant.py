# own code (12-07, kaggle-notes #23): driver for loader_plant.c (fast planting search, type-B loaders).
# Writes the images phi(e_o (x) e_c) in Q = Full/V coordinates, the frontier's first m0 products as a start, runs the C
# search on several cores, then checks every deficit-0 planting in Python (loader_tdec.state_eval) and tries to complete
# a parity basis (loader_tdec.local_search). A found decomposition is written as JSON {k, products: [[z, a, b], ...]}.
# usage: python3 -I loader_plant.py <angle_k.kmx> <base.npz> <k> <m0> <target_waste> <seconds> <workers> <mode> <outdir>
import sys, os, json, random, subprocess
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_tdec import setup, products_of, state_eval, el, span_of, local_search

def main():
    path, base, k, m0, target, secs, nw, mode, out = sys.argv[1:10]
    k, m0, target, nw = int(k), int(m0), int(target), int(nw)
    os.makedirs(out, exist_ok=True)
    X, R, G, V = setup(path, base, k); prods = products_of(X, G)
    free = [i for i in range(245) if i not in V.piv]; assert len(free) == 94
    def coord(e):
        r = V.fred(e); c = 0
        for t, i in enumerate(free):
            if r >> i & 1: c |= 1 << t
        return c
    start = [p for p in prods[:m0] if p[2]]
    lines = [f'94 {target} {len(start)} 400']
    for o in range(35):
        for c in range(7): lines.append(f'{o} {c} {coord(el(1 << o, 1 << c)):x}')
    for z, a, b in start: lines.append(f'{z:x} {a} {b}')
    inp = os.path.join(out, f'plant_in{k}.txt'); open(inp, 'w').write('\n'.join(lines) + '\n')
    exe = os.path.join(out, 'loader_plant')
    if not os.path.exists(exe): subprocess.run(['gcc', '-O3', '-march=native', '-o', exe, '/home/user/kaggle-competitions/qcc/tools/loader_plant.c'], check=True)
    logf = open(os.path.join(out, f'plant_k{k}_t{target}.log'), 'a')
    procs = [subprocess.Popen([exe, str(1000 * k + s + 17 * target), secs, mode], stdin=open(inp), stdout=subprocess.PIPE, stderr=logf, text=True) for s in range(nw)]
    res = [p.communicate()[0] for p in procs]
    sols = []; bests = []
    for txt in res:
        for l in txt.split('\n'):
            t = l.split()
            if not t: continue
            if t[0] == 'BEST': bests.append(int(t[1]))
            elif t[0] == 'SOL':
                v = t[3:]; sols.append([(int(v[i], 16), int(v[i + 1]), int(v[i + 2])) for i in range(0, len(v), 3)])
    print(f'k {k} target waste {target} (r = {(151 + target) // 2}, frontier {len(prods)}): best deficit per worker {bests}, deficit-0 plantings {len(sols)}', flush=True)
    rng = random.Random(k)
    for si, pl in enumerate(sols[:30]):
        H, pool, d = state_eval(V, [e for z, a, b in pl for e in (el(z, a), el(z, b))], rng)
        pool = list(dict.fromkeys(pool))
        w = H.dim() - 151
        print(f'  sol {si}: {len(pl)} planted, waste {w}, deficit {d}, pool {len(pool)}', flush=True)
        if d: continue
        for rep in range(3):
            ch, dd = local_search(H, [], pool, rng, H.dim(), iters=4000)
            print(f'    parity basis attempt {rep}: {dd}/{H.dim()} with {len(ch)} pairs', flush=True)
            if dd == H.dim():
                S = span_of([e for z, a, b in ch for e in (el(z, a), el(z, b))])
                assert S.dim() == 2 * len(ch) and all(S.has(v) for h, (v, c) in V.piv.items())
                fn = os.path.join(out, f'sol_k{k}_r{len(ch)}.json')
                json.dump({'k': k, 'products': [[int(z), int(a), int(b)] for z, a, b in ch]}, open(fn, 'w'))
                print(f'  FOUND r = {len(ch)} (frontier {len(prods)}) -> {fn}', flush=True); return

if __name__ == '__main__':
    main()
