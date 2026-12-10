# own code (12-06): shared extractor for the 2-level AND-XOR (XAG) form of one ANGLE_k chemistry loader, on the
# verifier's lanes (same lane model as loader_xag.py: forward pass = addresses with batch k-1 in the word registers,
# reverse pass = addresses with batch k). Returns the feature span (constant, address bits, word bits, L1 ANDs),
# the L2 products with their two factors, the 35 outputs and the exact targets.
# usage as a module: from loader_l2 import load; X = load(kmx_path, base_npz, k)
#        as a script: python3 -I loader_l2.py <a.kmx> <b.kmx> <base.npz> <k>   (compares two loaders of one k)
import sys, numpy as np
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from trace import parse

class Span:
    def __init__(self): self.piv = {}
    def red(self, v, c=0, track=False):
        while v:
            h = v.bit_length() - 1; p = self.piv.get(h)
            if p is None: break
            v ^= p[0]; c ^= p[1]
        return (v, c) if track else v
    def add(self, v, tag=0):
        v, c = self.red(v, tag, True)
        if v: self.piv[v.bit_length() - 1] = (v, c)
        return v != 0
    def fred(self, v, c=0, track=False):
        # full (canonical, linear) reduction: clear every pivot bit, not only the leading ones
        for h in sorted(self.piv, reverse=True):
            if v >> h & 1:
                p = self.piv[h]; v ^= p[0]; c ^= p[1]
        return (v, c) if track else v
    def has(self, v): return self.red(v) == 0
    def copy(self): s = Span(); s.piv = dict(self.piv); return s
    def dim(self): return len(self.piv)

def load(path, base, k, J=5):
    B = np.load(base); words = B['words'].astype(np.int64); A = words.shape[0]; brot = int(B['brot'])
    regs, names = {}, {}
    for ln in open(path):
        t = ln.split()
        if t and t[0] == 'APPEND_TO_REGISTER': regs.setdefault(t[2], []).append(int(t[1][1:]))
        elif t and t[0] == 'REGISTER': names[t[2].strip('"')] = t[1]
    sel = regs[names['selection']]; wregs = [regs[names[f'word_{j}']] for j in range(J)]
    wq = {qq for w in wregs for qq in w}
    def batch(kk): return np.zeros((A, J), np.int64) if kk < 0 else words[:, J * kk:J * kk + J]
    init = np.concatenate([batch(k - 1), batch(k)]); addr = np.tile(np.arange(A), 2); L = 2 * A; FULL = (1 << L) - 1
    def vec(bits): return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder='little').tobytes(), 'little')
    ops = parse(path)
    nq = 1 + max(int(a[1:]) for o, AA, c in ops for a in AA if a.startswith('q'))
    q = [0] * nq
    for i, qq in enumerate(sel): q[qq] = vec((addr >> i) & 1)
    for j in range(J):
        for i, qq in enumerate(wregs[j]): q[qq] = vec((init[:, j] >> i) & 1)
    basis0 = [FULL] + [q[qq] for qq in sel] + [q[qq] for w in wregs for qq in w]
    ands = []
    for op, AA, c in ops:
        if op == 'CX': x, y = (int(s[1:]) for s in AA); q[y] ^= q[x]
        elif op == 'X': q[int(AA[0][1:])] ^= FULL
        elif op == 'CCX':
            x, y, t = (int(s[1:]) for s in AA); g = q[x] & q[y]
            ands.append((q[x], q[y], g, q[t] == 0 and t not in wq)); q[t] ^= g
        elif op == 'HMR': q[int(AA[0][1:])] = 0
        elif op in ('CZ', 'Z'): pass
        else: raise ValueError(op)
    outs = [q[qq] for w in wregs for qq in w]
    exp = np.concatenate([batch(k), batch(k - 1)])
    tgt = [vec((exp[:, j] >> i) & 1) for j in range(J) for i in range(brot)]
    assert outs == tgt, 'loader does not reproduce the words'
    # the delta each output gets (output xor its initial value) -- what the AND-XOR network must produce
    ini = [vec((init[:, j] >> i) & 1) for j in range(J) for i in range(brot)]
    delta = [o ^ i0 for o, i0 in zip(outs, ini)]
    l1 = [a for a in ands if a[3]]; l2 = [a for a in ands if not a[3]]
    return dict(A=A, L=L, FULL=FULL, basis0=basis0, l1=l1, l2=l2, ands=ands, outs=outs, delta=delta, nq=nq,
                sel=sel, wregs=wregs, vec=vec)

if __name__ == '__main__':
    pa, pb, base, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    X, Y = load(pa, base, k), load(pb, base, k)
    for nm, Z in (('a', X), ('b', Y)):
        print(nm, 'L1', len(Z['l1']), 'L2', len(Z['l2']), 'qubits', Z['nq'])
    # same L1 feature span?
    FX = Span(); [FX.add(v) for v in X['basis0'] + [a[2] for a in X['l1']]]
    FY = Span(); [FY.add(v) for v in Y['basis0'] + [a[2] for a in Y['l1']]]
    print('feature span dims', FX.dim(), FY.dim(), 'Y L1 in X span', sum(FX.has(a[2]) for a in Y['l1']), '/', len(Y['l1']))
    print('identical L1 lane vectors', len(set(a[2] for a in X['l1']) & set(a[2] for a in Y['l1'])))
    # L2 products: identical lane vectors, and same (factor pair) up to feature span
    PX = [a[2] for a in X['l2']]; PY = [a[2] for a in Y['l2']]
    print('identical L2 products', len(set(PX) & set(PY)))
    SX = FX.copy(); [SX.add(p) for p in PX]
    print('Y products in span(F_X + P_X):', sum(SX.has(p) for p in PY), '/', len(PY))
    # products equal modulo the feature span
    def key(F, p): return F.red(p)
    kx = {key(FX, p) for p in PX}; print('Y products equal to some X product mod F:', sum(key(FX, p) in kx for p in PY))
    # how many X products are needed for the Y span: dim(span(PX) + span(PY)) mod F
    S = FX.copy(); n0 = S.dim(); [S.add(p) for p in PX]; n1 = S.dim(); [S.add(p) for p in PY]; n2 = S.dim()
    print('dim mod F: P_X', n1 - n0, ' P_X+P_Y', n2 - n0)
    S = FX.copy(); [S.add(p) for p in PY]; print('dim mod F: P_Y', S.dim() - n0)
    D = FX.copy(); [D.add(d) for d in X['delta']]; print('dim of deltas mod F', D.dim() - n0)
