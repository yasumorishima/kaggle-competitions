"""Own classical model of a quadratic-node Schur (raw continued-fraction) syndrome extraction, written from the
published description (jday96314 QuantumAI-archive, iteration 6 agent14 notes); records every zero divisor
(extension pole, den==0 for a pair (i,j)) and zero Schur pivots. GF(2^12) modulus 0x1053 (same as the hosts')."""
import json, sys, random
MOD = 0x1053
EX = []; v = 1
for _ in range(4095):
    EX.append(v); v <<= 1
    if v & 4096: v ^= MOD
LG = [0] * 4096
for j, x in enumerate(EX): LG[x] = j
EX3 = EX * 3
def mul(a, b): return EX3[LG[a] + LG[b]] if a and b else 0
def inv(a): return EX[(4095 - LG[a]) % 4095]
def tr(a):
    t = 0
    for _ in range(12): t ^= a; a = mul(a, a)
    return t
K = next(a for a in range(1, 4096) if tr(a) == 1)
M = 4095
def emul(x, y):
    a, b = x & M, x >> 12; c, d = y & M, y >> 12
    ac = mul(a, c); bd = mul(b, d); cr = mul(a ^ b, c ^ d) ^ ac
    return (ac ^ mul(K, bd)) | (cr << 12)
def einv(x):
    a, b = x & M, x >> 12
    nm = mul(a, a) ^ mul(a, b) ^ mul(K, mul(b, b)); iv = inv(nm)
    return mul(a ^ b, iv) | (mul(b, iv) << 12)
def bmul(x, c): return mul(x & M, c) | (mul(x >> 12, c) << 12)
def pprod(a, b):
    c = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b): c[i + j] ^= mul(x, y)
    return c
def node_maps(n):
    nodes = [(2 * i) | (1 << 12) for i in range(n)]; kap = [mul(2 * i, 2 * i) ^ (2 * i) ^ K for i in range(n)]
    P = [1]
    for k in kap: P = pprod(P, [k, 1, 1])
    maps = []
    for al in nodes:
        q = [0] * (2 * n); q[-1] = P[-1]
        for j in reversed(range(2 * n - 1)): q[j] = P[j + 1] ^ emul(al, q[j + 1])
        assert P[0] ^ emul(al, q[0]) == 0
        maps.append(q)
    return nodes, kap, maps
def syndrome(pos, val, N=70):
    """hosts' convention: S_k = sum_j e_j alpha^{(k+1) pos_j}, k = 0..N-1"""
    s = [0] * N
    for p, e in zip(pos, val):
        x = EX[p % 4095]; pw = x
        for k in range(N): s[k] ^= mul(e, pw); pw = mul(pw, x)
    return s
NODES, KAP, MAPS = node_maps(35)
def transform(s):
    out = []
    for q in MAPS:
        v = 0
        for c, x in zip(q, s): v ^= bmul(c, x)
        out.append(v)
    return out
def extract(s):
    """raw extraction: returns list of (i, j) with den == 0 and the number of zero b heads"""
    v = transform(s); n = len(v); poles = []; zb = []
    for i in range(n):
        b = v[i] >> 12; a = (v[i] & M) ^ mul(NODES[i] & M, b)
        if b == 0: zb.append(i)
        for j in range(i + 1, n):
            den = v[j] ^ a ^ bmul(NODES[j], b)
            if not den: poles.append((i, j)); v[j] = 0
            else: v[j] = bmul(einv(den), KAP[i] ^ KAP[j])
    return poles, zb
if __name__ == '__main__':
    for path in sys.argv[1:]:
        for line in open(path):
            r = json.loads(line); s = syndrome(r['pos'], r['vals'])
            poles, zb = extract(s)
            print(path.split('/')[-1], r['batch'], r['shot'], 'w', r['weight'], 'poles', poles, 'zero_b', zb)
