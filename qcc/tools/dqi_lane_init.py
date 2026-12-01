# initial lane values (W*64 shots from the host's DQI sampler) for a DQI kmx: qinit.bin (NQ x W u64), binit.bin (NB x W u64)
import sys, os, re, numpy as np
H, kmx, out, W, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi')]
import kickmix as km
import verify_submission_dqi as V
spec = V.ProblemSpecDQI.benchmark_instance(); T = V.FieldTables(km.GF2Field(spec.degree))
regs = {}; names = {}
with open(kmx) as f:
    for ln in f:
        t = ln.split()
        if t[0] == 'APPEND_TO_REGISTER': regs.setdefault(t[2], []).append(t[1])
        elif t[0] == 'REGISTER': names[t[1]] = t[2].strip('"')
        else: break
L = 64 * W
syn, mb, ph = V.sample_shots(spec, T, np.random.default_rng(seed), L)
NQ, NB = 900, 691866
qi = np.zeros((NQ, L), bool); bi = np.zeros((NB, L), bool)
for rid, nm in names.items():
    i = int(nm[1:]); arr = syn if nm[0] == 'S' else mb; tgt = qi if nm[0] == 'S' else bi
    for k, x in enumerate(regs[rid]):
        tgt[int(x[1:])] = (arr[:, i] >> k) & 1
pk = lambda a: np.packbits(a, axis=1, bitorder='little').view(np.uint64)
pk(qi).tofile(os.path.join(out, 'qinit.bin')); pk(bi).tofile(os.path.join(out, 'binit.bin'))
print('lanes', L, 'weights hist', np.bincount((syn != 0).any(1).astype(int)))
