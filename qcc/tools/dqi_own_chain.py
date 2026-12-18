"""(own, Q-C v4) Pure classical helpers shared by dqi_own_gen4.py and its model check (100% our code).

  * views: a "view" of a register is (reg, L) with value = L . bits(reg) over GF(2); squarings x -> x^(2^j) are
    linear, so a power-of-two power of a register is a view of the same register (no gates).
  * kara_terms(B, fmul, fpow): our Karatsuba split of the GF(2^B) product into bilinear terms (a_mask, b_mask, o):
        x * y = sum_p (parity(a_p . x) * parity(b_p . y)) * o_p        (o_p a reduced field element)
  * chain_plan(B): Itoh-Tsujii addition chain for v^(2^(B-1)-1); the inverse is the square of the last element.
        Each step: a_new = (a_i)^(2^j) * a_k  (a view of a_i times a plain register).
  * form_mask(m, L): the mask over register bits of the parity of value bits m under view L.
"""


def sq_matrix(B, fmul):
    """L[r][c] = bit r of (x^c)^2 = bit r of x^(2c) (squaring is GF(2)-linear)."""
    cols = [fmul(1 << c, 1 << c) for c in range(B)]
    return [[(cols[c] >> r) & 1 for c in range(B)] for r in range(B)]


def mat_mul(A, Bm):
    n, k, m = len(A), len(Bm), len(Bm[0])
    return [[sum(A[i][t] & Bm[t][j] for t in range(k)) & 1 for j in range(m)] for i in range(n)]


def mat_pow(M, e):
    n = len(M); R = [[int(i == j) for j in range(n)] for i in range(n)]
    for _ in range(e): R = mat_mul(M, R)
    return R


def ident(B): return [[int(i == j) for j in range(B)] for i in range(B)]


def form_mask(m, L):
    """bits over the register of parity(m & (L . x))."""
    B = len(L); out = 0
    for c in range(B):
        s = 0
        for r in range(B):
            if (m >> r) & 1: s ^= L[r][c]
        if s: out |= 1 << c
    return out


def _kara(n):
    if n == 1: return [(1, 1, 1)]
    if n == 2: return [(1, 1, 0b011), (2, 2, 0b110), (3, 3, 0b010)]
    if n == 3:
        return [(1, 1, 0b00111), (2, 2, 0b01110), (4, 4, 0b11100), (3, 3, 0b00010), (5, 5, 0b00100), (6, 6, 0b01000)]
    h = (n + 1) // 2; lo = (1 << h) - 1; out = []
    for a, b, p in _kara(h): out.append((a, b, p ^ (p << h)))
    for a, b, p in _kara(n - h): out.append((a << h, b << h, (p << h) ^ (p << 2 * h)))
    def fold(m): return ((m & lo) | ((m & lo) << h)) & ((1 << n) - 1)
    for a, b, p in _kara(h): out.append((fold(a), fold(b), p << h))
    return out


def kara_terms(B, fpow):
    """terms (a, b, o) with o the reduced field element of the unreduced product mask p."""
    out = []
    for a, b, p in _kara(B):
        o = 0
        for k in range(2 * B):
            if (p >> k) & 1: o ^= (fpow(2, k) if k else 1)
        if o: out.append((a, b, o))
    return out


def chain_plan(B):
    """steps (new_index, i, j, k): a_new = a_i^(2^j) * a_k, with a_1 = v; ends at a_(B-1) = v^(2^(B-1)-1)."""
    k = B - 1; bits = bin(k)[3:]; cur = 1; steps = []
    for bt in bits:
        steps.append((2 * cur, cur, cur, cur)); cur *= 2
        if bt == '1':
            steps.append((cur + 1, cur, 1, 1)); cur += 1
    assert cur == k
    return steps
