"""(own) Q-B step 1 helper: load a DQI .kmb, write lane inputs (qinit.bin / binit.bin, W*64 shots from the host's
sampler), print the op statistics and register map, then stream the circuit as kmx text into <kmx out> (a fifo).
usage: python3.13 -I dqi_life_init.py <host dir> <circuit.kmb> <out dir> <W> <seed> <kmx out (fifo or file)>"""
import sys, os, json, numpy as np
H, kmb, out, W, seed, kmx = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi')]
import kickmix as km
import verify_submission_dqi as V
c = km.Circuit.from_file(kmb, 'kmb')
NQ, NB = c.num_qubits, c.num_bits
spec = V.ProblemSpecDQI.benchmark_instance(); T = V.FieldTables(km.GF2Field(spec.degree))
L = 64 * W
syn, mb, ph = V.sample_shots(spec, T, np.random.default_rng(seed), L)
qi = np.zeros((NQ, L), bool); bi = np.zeros((NB, L), bool); regmap = {}
for name, reg in c.register_data.items():
    i = int(name[1:]); idx = [int(str(x)[1:]) for x in reg]; regmap[name] = idx
    arr, tgt = (syn, qi) if name[0] == 'S' else (mb, bi)
    for k, x in enumerate(idx): tgt[x] = (arr[:, i] >> k) & 1
pk = lambda a: np.packbits(a, axis=1, bitorder='little').view(np.uint64)
pk(qi).tofile(os.path.join(out, 'qinit.bin')); pk(bi).tofile(os.path.join(out, 'binit.bin'))
json.dump({'NQ': NQ, 'NB': NB, 'L': L, 'seed': seed, 'nops': len(c),
           'stats': {str(k): int(v) for k, v in dict(c.operation_statistics()).items()},
           'S': {k: v for k, v in regmap.items() if k[0] == 'S'}}, open(os.path.join(out, 'meta.json'), 'w'))
print('NQ', NQ, 'NB', NB, 'ops', len(c), dict(c.operation_statistics()), flush=True)
c.to_file(kmx, format='kmx')
print('kmx written', flush=True)
