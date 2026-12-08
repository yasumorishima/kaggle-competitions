"""Static scan of a DQI kmx for CCX that uncompute an AND computed earlier inside a conditional block
(flag-tracked measurement-based uncomputation, the 12-08 frontier pattern), plus plain uncomputes.
Values are GF(2) sums of atoms, kept as XOR of random 64-bit hashes. usage: mbu_scan.py file.kmx out.json"""
import sys, json, random
R = random.Random(12345)
def fresh(): return R.getrandbits(64)
ONE = fresh()
M = (1 << 64) - 1
def andatom(a, b):
    if a > b: a, b = b, a
    x = (a * 0x9E3779B97F4A7C15 ^ b * 0xC2B2AE3D27D4EB4F ^ 0x165667B19E3779F9) & M
    x ^= x >> 31; x = (x * 0xBF58476D1CE4E5B9) & M; x ^= x >> 29
    return x | 1
def condatom(fid, d):
    x = (fid * 0x94D049BB133111EB ^ d * 0x2545F4914F6CDD1D ^ 0x5851F42D4C957F2D) & M
    x ^= x >> 29; x = (x * 0xD6E8FEB86659FD93) & M; x ^= x >> 32
    return x
h = {}  # qubit -> hash
def H(q): return h.get(q, 0)
stack = []  # frames: [fid, cond, saved{q:old}]
andset = set()
cond_of = {}   # cond atom -> (delta, fid, cond)
frames = {}    # fid -> cond bit
plain = []; flagged = []
ln = 0
def setq(q, v):
    if stack:
        s = stack[-1][2]
        if q not in s: s[q] = H(q)
    h[q] = v
def pop():
    fid, cond, saved = stack.pop()
    for q, old in saved.items():
        new = H(q)
        if new == old: v = old
        else:
            d = new ^ old; c = condatom(fid, d); v = old ^ c
            if d in andset: cond_of[c] = (d, fid, cond)
        if stack:
            s = stack[-1][2]
            if q not in s: s[q] = old
        h[q] = v
f = open(sys.argv[1], 'rb')
for raw in f:
    ln += 1
    c0 = raw[0]
    if c0 == 65:   # APPEND_TO_REGISTER: an input/output qubit, unknown value
        q = raw.split()[1]
        if q not in h: h[q] = fresh()
        continue
    if c0 == 66 or c0 == 78: continue   # BIT_*, NEG
    p = raw.split()
    op = p[0]
    cnd = None
    if len(p) >= 3 and p[-2] == b'if':
        cnd = p[-1]; p = p[:-2]
    if op == b'PUSH_CONDITION':
        stack.append([ln, cnd, {}]); continue
    if op == b'POP_CONDITION':
        pop(); continue
    if op in (b'Z', b'CZ', b'CCZ', b'S', b'T', b'S_DAG', b'T_DAG', b'REGISTER', b'NEG'): continue
    single = cnd is not None
    if single: stack.append([ln, cnd, {}])
    if op == b'CX':
        setq(p[2], H(p[2]) ^ H(p[1]))
    elif op == b'X':
        setq(p[1], H(p[1]) ^ ONE)
    elif op == b'SWAP':
        a, b = H(p[1]), H(p[2]); setq(p[1], b); setq(p[2], a)
    elif op == b'CCX':
        ha, hb, ht = H(p[1]), H(p[2]), H(p[3]); A = andatom(ha, hb)
        if ht == A:
            plain.append([ln, p[1].decode(), p[2].decode(), p[3].decode(), len(stack)])
        elif ht in cond_of and cond_of[ht][0] == A:
            d, fid, fc = cond_of[ht]
            flagged.append([ln, p[1].decode(), p[2].decode(), p[3].decode(), fid, fc.decode() if fc else None,
                            [s[1].decode() if s[1] else None for s in stack], single])
        andset.add(A); setq(p[3], ht ^ A)
    elif op in (b'HMR', b'R', b'MR'):
        setq(p[1], 0)
    else:
        setq(p[1], fresh())
        if len(p) > 2 and p[2][:1] == b'q': setq(p[2], fresh())
    if single: pop()
json.dump({'lines': ln, 'plain': plain, 'flagged': flagged}, open(sys.argv[2], 'w'))
print('lines', ln, 'plain', len(plain), 'flagged', len(flagged))
