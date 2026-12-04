"""(12-04) Replica of the hosts' DQI verify() (same seed derivation, same sampling, same per-batch sim seeds) that also
records the error weight of each failed shot. usage: vfails.py <host> <dqi.kmb> <salt> [workers]"""
import json, os, sys, multiprocessing as mp
import numpy as np
H = sys.argv[1]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi')]
import kickmix as km
import verify_submission_dqi as V
G = {}
def init(p):
    G['c'] = km.Circuit.from_file(p, 'kmb')
def run(task):
    start, rs, ss = task; c = G['c']; spec = V.ProblemSpecDQI.benchmark_instance()
    tables = V.FieldTables(km.GF2Field(spec.degree))
    wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    rng = np.random.default_rng(rs)
    # same rng call order as V.sample_shots, keeping the weights
    mx = (1 << tables.degree) - 1
    w = rng.choice(len(wp), size=256, p=wp)
    mbuc = rng.integers(0, mx, size=(256, spec.m), endpoint=True, dtype=np.int64)
    syn = np.zeros((256, spec.n), dtype=np.int64); ph = np.zeros(256, dtype=bool)
    rows = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]
    for shot in np.flatnonzero(w):
        k = int(w[shot]); pos = rng.choice(spec.m, size=k, replace=False)
        vals = rng.integers(1, mx, size=k, endpoint=True, dtype=np.int64)
        exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
        syn[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
        ph[shot] = sum(int(x).bit_count() for x in vals & mbuc[shot, pos]) & 1 == 1
    s_q, m_b, anc = V.validate_registers(c, spec)
    sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=True, seed=ss)
    sim.use_same_registers_as(c)
    inp = V.to_bits(syn, spec.degree)
    sim.write_across_shots(km.array(s_q), inp); sim.write_across_shots(km.array(m_b), V.to_bits(mbuc, spec.degree))
    sim.do(c)
    flip = sim.read_phase_flipped_across_shots(); regd = sim.read_across_shots(km.array(s_q)) ^ inp
    junk = sim.read_across_shots(anc) if len(anc) else np.zeros((0, 256), bool)
    ve = regd.any(axis=0) | junk.any(axis=0); pe = (flip ^ ph) & ~ve
    st = sim.operation_statistics()
    return [(start + int(s), 'value' if ve[s] else 'phase', int(w[s]), int(regd[:, s].sum()), int(junk[:, s].sum())) for s in np.flatnonzero(ve | pe)], int(st.num_toffoli_like)
if __name__ == '__main__':
    p, salt = sys.argv[2], sys.argv[3]; nw = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    c = km.Circuit.from_file(p, 'kmb'); h = V._circuit_sha256(c); del c
    base = V._initial_seed(h, salt); N = 102400; starts = range(0, N, 256)
    seeds = np.random.SeedSequence(base, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)
    tasks = [(s, int.from_bytes(seeds[i, 0], 'little'), int.from_bytes(seeds[i, 1], 'little')) for i, s in enumerate(starts)]
    with mp.get_context('fork').Pool(nw, initializer=init, initargs=(p,)) as pool:
        res = pool.map(run, tasks)
    fails = [f for r in res for f in r[0]]; tof = sum(r[1] for r in res) / N
    print(json.dumps({'file': h[:8], 'salt': salt, 'fails': len(fails), 'toffoli': tof, 'list': fails}), flush=True)
