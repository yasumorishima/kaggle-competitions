"""Affine invariants of the state over passing lanes, and the failing lanes that violate them (our analysis code).

At each snapshot of dqi_stage_snap.py (run with about 1,000 passing lanes, more than the 900 qubits, so that a relation
that holds on all passing lanes is a real invariant, not chance): find every GF(2)-affine relation among the qubits that
holds on all passing lanes (sum of a set of qubits = constant) and count how many independent ones each failing lane
breaks. The earliest snapshot where a failing lane breaks one bounds the first divergence from above.
usage: python dqi_affine_inv.py <snap.pkl>"""
import sys, pickle
D = pickle.load(open(sys.argv[1], 'rb')); lanes = D['lanes']; NL = len(lanes)
fails = [i for i, l in enumerate(lanes) if l[0] == 'FAIL']; PM = sum(1 << i for i, l in enumerate(lanes) if l[0] == 'pass')
print('lanes', NL, 'passing', bin(PM).count('1'))
for t in sorted(D['snaps']):
    q = D['snaps'][t]; names = sorted(q) + ['ONE']
    vecs = [q[x] for x in names[:-1]] + [(1 << NL) - 1]
    piv = {}                                   # pivot bit -> (pass-reduced full vector, combination mask)
    viol = {f: 0 for f in fails}; nrel = 0; ex = {f: None for f in fails}
    for idx, v in enumerate(vecs):
        comb = 1 << idx
        while v & PM:
            p = ((v & PM) & -(v & PM)).bit_length() - 1
            if p not in piv: piv[p] = (v, comb); break
            w, c = piv[p]; v ^= w; comb ^= c
        else:
            nrel += 1
            for f in fails:
                if (v >> f) & 1:
                    viol[f] += 1
                    if ex[f] is None: ex[f] = [names[i] for i in range(len(names)) if (comb >> i) & 1][:12]
    print(f'op {t}: rank {len(piv)}, relations {nrel}, violated by fail lanes {[viol[f] for f in fails]}', flush=True)
    for f in fails:
        if ex[f]: print(f'   lane {f} example relation (first qubits): {ex[f]}')
