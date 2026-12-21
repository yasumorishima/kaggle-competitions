"""(own) scan of the Horner design: model check over every x (inv_own_horner) + circuit build counts (inv_own_build).
usage: python3 -I inv_own_scan.py <kickmix dir> <outdir> [extra build opts]"""
import sys, os, subprocess, re, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inv_own_horner as HM
KM, OUTD = sys.argv[1], sys.argv[2]; EXTRA = sys.argv[3:]
here = os.path.dirname(os.path.abspath(__file__))
for K, p in [(6, 3), (6, 4), (7, 3), (8, 2), (8, 3), (9, 2), (10, 2)]:
    best = None
    for F0, d in itertools.product([27, 28, 29], [0, 1, 2, 3, 4]):
        F = [F0 - k * (K - 3) + d * (k > 0) for k in range(p + 1)]
        if min(F) < 4: continue
        try:
            C = HM.recenter(K, p, F, HM.fit_tables(K, p, F)); r = HM.check(K, p, F, C, F0 + 10)
        except AssertionError as e:
            continue
        if not r['worst'] < 0.97: continue
        out = os.path.join(OUTD, f'scan_{K}_{p}_{F0}_{d}.kmb')
        o = subprocess.run(['python3.13', '-I', os.path.join(here, 'inv_own_build.py'), KM, str(K), str(p)]
                           + [str(f) for f in F[::-1]] + [str(F0 + 10), out] + EXTRA, capture_output=True, text=True).stdout
        m = re.search(r'Q=(\d+) Toffoli=(\d+) T=(\d+)', o)
        Q, T, Tt = int(m[1]), int(m[2]), int(m[3])
        Cc = T + r['c_rot']; score = Q * Cc
        print(f'K={K} p={p} F={F[::-1]} worst {r["worst"]:.3f} Q={Q} Toff={T} Crot={r["c_rot"]:.1f} C={Cc:.1f} score={score:.0f}', flush=True)
        if best is None or score < best[0]: best = (score, F)
    print('BEST', K, p, best, flush=True)
