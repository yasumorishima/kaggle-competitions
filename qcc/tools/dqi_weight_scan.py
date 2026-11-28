"""Fail rate of a DQI circuit by error weight, on inputs drawn at a fixed weight (our analysis code; uses the hosts'
kickmix simulator and verifier helpers). Counts shots whose syndrome register is not restored or whose ancillas stay dirty.
usage: python dqi_weight_scan.py <host dir> <dqi.kmb> <weights comma list> [shots per weight, multiple of 256]"""
import os, sys
import numpy as np
H = sys.argv[1]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi')]
import kickmix as km
import verify_submission_dqi as V
spec = V.ProblemSpecDQI.benchmark_instance(); T = V.FieldTables(km.GF2Field(spec.degree))
c = km.Circuit.from_file(sys.argv[2], 'kmb'); s_q, m_b, anc = V.validate_registers(c, spec)
NS = int(sys.argv[4]) if len(sys.argv) > 4 else 256
rng = np.random.default_rng(5)
mx = (1 << T.degree) - 1; rows = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]
for w in [int(x) for x in sys.argv[3].split(',')]:
    bad = 0
    for _ in range(NS // 256):
        syn = np.zeros((256, spec.n), np.int64)
        for s in range(256):
            pos = rng.choice(spec.m, size=w, replace=False); vals = rng.integers(1, mx, size=w, endpoint=True)
            exps = (T.log[vals][None, :] + rows * pos[None, :]) % T.order
            syn[s] = np.bitwise_xor.reduce(T.antilog[exps], axis=1)
        mb = rng.integers(0, mx, size=(256, spec.m), endpoint=True)
        sim = km.Simulator(batch_size=256, debug_print=False, seed=int(rng.integers(1 << 30)))
        sim.use_same_registers_as(c); inp = V.to_bits(syn, spec.degree)
        sim.write_across_shots(km.array(s_q), inp); sim.write_across_shots(km.array(m_b), V.to_bits(mb, spec.degree))
        sim.do(c)
        ve = (sim.read_across_shots(km.array(s_q)) ^ inp).any(axis=0)
        if len(anc): ve |= sim.read_across_shots(anc).any(axis=0)
        bad += int(ve.sum())
    print(f'weight {w}: {bad} of {NS} shots fail', flush=True)
