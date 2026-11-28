"""(dqi_trace_qubits.py) Print every op in [A, B) that touches the qubits in WATCH, with lane values. From dqi_trace_break.py.
Op-level trace: report every op whose target qubit is constant over all passing lanes but differs in a
failing lane (a transient flag that only failing inputs set), with the first ones in full. Based on dqi_stage_snap.py.

Snapshot every qubit of a DQI kmx circuit at given op indices, over failing + passing input lanes (our analysis code).

Classical lane simulation as in kmx_lanes.py. Inputs: the failing shots (fails.jsonl from dqi_fails.py) and passing
shots drawn with seed 9 (their true errors are kept, so the analysis can relate qubits to the decoder's quantities).
usage: SNAP=op1,op2,... SNAPOUT=out.pkl python dqi_stage_snap.py <host dir> <circuit.kmx> <fails.jsonl> [n passing]
"""
import json, os, sys, random, pickle
import numpy as np
H = sys.argv[1]
sys.path[:0] = [os.path.join(H, 'kickmix'), os.path.join(H, 'verifiers', 'dqi'), os.path.dirname(os.path.abspath(__file__))]
import kickmix as km
import verify_submission_dqi as V
import dqi_fails as F
spec = V.ProblemSpecDQI.benchmark_instance(); T = V.FieldTables(km.GF2Field(spec.degree))
wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
lanes = []
for line in open(sys.argv[3]):
    d = json.loads(line)
    syn, _, _, _ = F.sample(spec, T, np.random.default_rng(d['seed']), 256, wp)
    lanes.append(('FAIL', syn[d['shot']], (d['pos'], d['vals'])))
npass = int(sys.argv[4]) if len(sys.argv) > 4 else 61
for seed in (9, 10, 11):
    syn, _, _, errs = F.sample(spec, T, np.random.default_rng(seed), 256, wp)
    for s in range(256):
        if errs[s] and len(errs[s][0]) >= 20 and len(lanes) < 3 + npass:
            lanes.append(('pass', syn[s], (list(map(int, errs[s][0])), list(map(int, errs[s][1])))))
L = len(lanes); ALL = (1 << L) - 1
SNAP = []
FL = (1 << 3) - 1; PM = ALL & ~FL; firsts = {f: [] for f in range(3)}; counts = {f: 0 for f in range(3)}; last_op = {}
A, B_ = int(os.environ['A']), int(os.environ['B'])
WATCH = set(os.environ['WATCH'].split(','))
def show(op):
    toks = op.split()
    qs = [x for x in toks[1:] if x.startswith('q')]
    if not (A <= n < B_) or not (set(qs) & WATCH): return
    vals = ' '.join(f'{x}:[f0={(Q(x)>>0)&1} f2={(Q(x)>>2)&1} f1={(Q(x)>>1)&1} pass1s={bin(Q(x)&PM).count("1")}]' for x in qs)
    print(n, op, '|', vals, '| cond', (stack[-1] >> 0) & 1, (stack[-1] >> 2) & 1, bin(stack[-1] & PM).count('1'), flush=True)
def chk(qq, v, op):
    show(op)
    pv = v & PM
    if pv == 0 or pv == PM:
        want = 1 if pv else 0
        for f in range(3):
            if ((v >> f) & 1) != want:
                counts[f] += 1
                if len(firsts[f]) < 12: firsts[f].append((n, op, qq, 'all-pass', want))
regs, cur, q, b = {}, {}, {}, {}
rnd = random.Random(1); stack = [ALL]; n = 0; inited = False; snaps = {}
def Q(t): return q.get(t, 0)
with open(sys.argv[2]) as f:
    for ln in f:
        t = ln.split(); op = t[0]; n += 1
        if n in SNAP: snaps[n] = dict(q)
        if op == 'APPEND_TO_REGISTER':
            regs.setdefault(t[2], []).append(t[1]); continue
        if op == 'REGISTER':
            cur[t[1]] = t[2].strip('"'); continue
        if not inited:
            inited = True
            for rid, name in cur.items():
                if name.startswith('S'):
                    i = int(name[1:])
                    for k, qq in enumerate(regs[rid]):
                        q[qq] = sum(((int(lanes[l][1][i]) >> k) & 1) << l for l in range(L))
        if n >= B_: break
        m = stack[-1]
        if len(t) > 2 and t[-2] == 'if':
            m &= b.get(t[-1], 0); t = t[:-2]
        if op == 'CX':
            if m: q[t[2]] = Q(t[2]) ^ (Q(t[1]) & m); chk(t[2], q[t[2]], ln.strip())
        elif op == 'BIT_INVERT': b[t[1]] = b.get(t[1], 0) ^ m
        elif op == 'BIT_STORE0': b[t[1]] = b.get(t[1], 0) & ~m
        elif op == 'BIT_STORE1': b[t[1]] = b.get(t[1], 0) | m
        elif op in ('CZ', 'Z', 'CCZ', 'NEG'): pass
        elif op == 'PUSH_CONDITION': stack.append(m)
        elif op == 'POP_CONDITION': stack.pop()
        elif op in ('Z', 'CZ', 'CCZ') and 0: pass
        elif op == 'SWAP':
            u, v = t[1], t[2]; x = (Q(u) ^ Q(v)) & m; q[u] = Q(u) ^ x; q[v] = Q(v) ^ x; show(ln.strip())
        elif op == 'CCX': q[t[3]] = Q(t[3]) ^ (Q(t[1]) & Q(t[2]) & m); chk(t[3], q[t[3]], ln.strip())
        elif op == 'X': q[t[1]] = Q(t[1]) ^ m; chk(t[1], q[t[1]], ln.strip())
        elif op == 'HMR':
            r = rnd.getrandbits(L); b[t[2]] = (b.get(t[2], 0) & ~m) | (r & m); q[t[1]] = Q(t[1]) & ~m; show(ln.strip())
        elif op == 'R': q[t[1]] = Q(t[1]) & ~m; show(ln.strip())
        else: raise ValueError(op)
print('ops', n, 'lanes', L)
for f in []:
    print('fail lane', f, 'weight', len(lanes[f][2][0]), 'ops breaking a pass-constant qubit', counts[f])
    for x in firsts[f]: print('   ', x)
