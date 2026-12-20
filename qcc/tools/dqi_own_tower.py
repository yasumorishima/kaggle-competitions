"""(own, Q-C v6) Subfield-tower arithmetic for GF(2^B) as bilinear term lists (100% our code, pure classical).

Everything is expressed over the polynomial basis of L = GF(2^B) that the registers use (kickmix's field), so the
circuit side only sees "terms" (f, g, o): GF(2)-linear forms f, g (bit masks over a register) and an output vector o.

  * mul_alg(k): a bilinear algorithm for the subfield K_k (degree k) of L:  u*v = sum_p f_p(u) g_p(v) o_p  for u, v in
    K_k, with f_p, g_p masks over the B polynomial-basis bits of L and o_p in L.  Built recursively: K_k is a degree-e
    extension of a subfield K_k' (k = e k'), the product of two degree-(e-1) polynomials over K_k' is interpolated at
    2e-1 points of K_k' u {inf} (needs 2e-1 <= 2^k' + 1), each point product being a K_k' product.  Ranks:
    GF(2^4) 9, GF(2^6) 15 (GF(4)^3), GF(2^8) 27, GF(2^12) 42 (GF(8)^4; plain Karatsuba is 54).
  * inversion through the norm:  for L = K[beta], beta + beta^q = 1 (q = |K|), x = x0 + x1 beta:
        x^-1 = conj(x) / N(x),  conj(x) = (x0 + x1) + x1 beta,  N(x) = x0 (x0 + x1) + gamma x1^2  in K,
    recursively down to a small base field where x^-1 is a quadratic map (GF(8): 3 monomials, GF(4)/GF(2): linear).
    A control bit z is applied at the bottom (z * N^-1 costs only the base field's width in ANDs).
  * the plan is a list of "steps", each computing one new register (basis = list of L elements) as
        linear part (forms of earlier registers) + sum of AND terms of forms of earlier registers,
    which the circuit generator realises with CCX and deletes by X-measurement with CZ/Z phase fix-ups (0 Toffoli).
"""


def popc(x): return bin(x).count('1') & 1


class GF2Lin:
    """coordinates w.r.t. a basis of L elements (ints) by Gaussian elimination."""
    def __init__(self, basis):
        self.basis = list(basis); self.rows = []          # (pivot vector, combination over basis indices)
        for i, v in enumerate(self.basis):
            comb = 1 << i
            for p, c in self.rows:
                if v ^ p < v: v ^= p; comb ^= c
            assert v, 'dependent basis'
            self.rows.append((v, comb)); self.rows.sort(key=lambda r: -r[0])
    def coords(self, x):
        comb = 0
        for p, c in self.rows:
            if x ^ p < x: x ^= p; comb ^= c
        assert x == 0, 'not in span'
        return comb


def mask_for(values_on_basis, basis, B):
    """an L-mask f (functional on L) with f(basis_j) = values_on_basis[j]; free on a complement."""
    # extend basis to all of L with unit vectors, set the functional 0 on the complement
    ext = list(basis)
    lin = GF2Lin(ext)
    for u in range(B):
        try:
            lin.coords(1 << u)
        except AssertionError:
            ext.append(1 << u); lin = GF2Lin(ext)
    vals = list(values_on_basis) + [0] * (len(ext) - len(basis))
    f = 0
    for u in range(B):
        c = lin.coords(1 << u)
        if popc(sum(vals[j] << j for j in range(len(ext))) & c): f |= 1 << u
    return f


class Tower:
    def __init__(self, B, fmul):
        self.B = B; self.mul = fmul; self.N = (1 << B) - 1
        self.alpha = 2
        assert self.pow(self.alpha, self.N) == 1
        self._alg = {}
    def pow(self, x, e):
        r = 1
        while e:
            if e & 1: r = self.mul(r, x)
            x = self.mul(x, x); e >>= 1
        return r
    def inv(self, x): return self.pow(x, self.N - 1)
    def gen(self, k):                       # generator of the subfield of degree k
        assert self.B % k == 0
        return self.pow(self.alpha, self.N // ((1 << k) - 1))
    def basis(self, k):                     # power basis of K_k
        t = self.gen(k); return [self.pow(t, j) for j in range(k)]
    def elems(self, k):
        g = self.gen(k); out = [0]; x = 1
        for _ in range((1 << k) - 1): out.append(x); x = self.mul(x, g)
        return out
    def frob(self, x, j): return self.pow(x, 1 << j)

    # ---------------- multiplication ----------------
    def mul_alg(self, k):
        if k in self._alg: return self._alg[k]
        B = self.B
        best = None
        for kp in range(1, k):
            if k % kp: continue
            e = k // kp
            if 2 * e - 1 > (1 << kp) + 1: continue
            r = (2 * e - 1) * len(self.mul_alg(kp))
            if best is None or r < best[0]: best = (r, kp)
        if k == 1:
            terms = [(1, 1, 1)]
        elif best is None:                  # polynomial Karatsuba over GF(2) in the power basis of K_k
            terms = self._kara_alg(k)
        else:
            terms = self._interp_alg(k, best[1])
        self._check(k, terms)
        self._alg[k] = terms
        return terms

    def _kara_alg(self, k):
        from dqi_own_chain import _kara
        bas = self.basis(k); lin = GF2Lin(bas); t = self.gen(k)
        coef = [mask_for([int(j == i) for j in range(k)], bas, self.B) for i in range(k)]
        def form(m):                        # parity of the power-basis coefficients in m
            f = 0
            for i in range(k):
                if (m >> i) & 1: f ^= coef[i]
            return f
        out = []
        for a, b, p in _kara(k):
            o = 0
            for j in range(2 * k):
                if (p >> j) & 1: o ^= self.pow(t, j)
            if o: out.append((form(a), form(b), o))
        return out

    def _interp_alg(self, k, kp):
        B = self.B; e = k // kp
        bk = self.basis(k); zeta = self.gen(k)
        bkp = self.basis(kp)
        # GF(2)-basis of K_k as {b'_a zeta^i}
        big = [self.mul(bkp[a], self.pow(zeta, i)) for i in range(e) for a in range(kp)]
        lin = GF2Lin(big)
        def comp(x, i):                     # K_k' component i of x in K_k (zeta-power basis over K_k')
            c = lin.coords(x); v = 0
            for a in range(kp):
                if (c >> (i * kp + a)) & 1: v ^= bkp[a]
            return v
        Kp = self.elems(kp)
        pts = Kp[:2 * e - 2]
        assert len(pts) == 2 * e - 2
        def evalp(x, p):
            if p is None: return comp(x, e - 1)
            v = 0; pp = 1
            for i in range(e):
                v ^= self.mul(comp(x, i), pp); pp = self.mul(pp, p)
            return v
        sub = self.mul_alg(kp)
        out = []
        for p in pts + [None]:
            if p is None:
                lam = 1
                for q in pts: lam = self.mul(lam, zeta ^ q)
            else:
                num = 1; den = 1
                for q in pts:
                    if q == p: continue
                    num = self.mul(num, zeta ^ q); den = self.mul(den, p ^ q)
                lam = self.mul(num, self.inv(den))
            for f, g, o in sub:
                fv = [popc(f & evalp(x, p)) for x in bk]
                gv = [popc(g & evalp(x, p)) for x in bk]
                out.append((mask_for(fv, bk, B), mask_for(gv, bk, B), self.mul(o, lam)))
        return out

    def _check(self, k, terms):
        bk = self.basis(k)
        for u in bk:
            for v in bk:
                s = 0
                for f, g, o in terms:
                    if popc(f & u) & popc(g & v): s ^= o
                assert s == self.mul(u, v), ('mul_alg check failed', k)

    # ---------------- inversion plan ----------------
    def inv_plan(self, k=None, ctl=True):
        """steps for y = z * x^-1 (x in K_k, register 'x' in the L polynomial basis when k == B).
        Each step: dict(name, basis, lin=[(src, mask_over_src_reg, out_vec)], terms=[(srcA, fA, srcB, fB, out_vec)],
        and_ctl=[(src, mask, out_vec)] for z AND form).  Masks are over the source register's own basis bits, out_vec
        over the new register's basis bits.  Register bases: 'x' -> basis of x's register (given by caller)."""
        raise NotImplementedError


def build_inverse_plan(T, xbasis, k):
    """Plan for y = z * x^-1, x in K_k held in a register with basis xbasis (list of L elements spanning K_k or L).
    Returns (steps, yname).  A step is (name, basis, lin, terms, zterms):
        lin:    [(src, f_mask_over_src, ovec)]          new ^= parity(f . src) * ovec
        terms:  [(srcA, fA, srcB, fB, ovec)]            new ^= parity(fA . A) parity(fB . B) * ovec
        zterms: [(src, f, ovec)]                        new ^= z * parity(f . src) * ovec
    ovec are bit masks over the new register's basis."""
    B = T.B
    regs = {'x': list(xbasis)}
    steps = []
    def pull(f_L, src):                     # an L-functional as a mask over register src's bits
        m = 0
        for j, bv in enumerate(regs[src]):
            if popc(f_L & bv): m |= 1 << j
        return m
    def outv(o, basis):
        return GF2Lin(basis).coords(o)
    cnt = [0]
    def rec(src, k):
        if k <= 3 and k % 2 == 1 or k <= 2:
            # base: x^-1 = x^(2^k - 2) as a quadratic map in coordinates of src; then z AND each bit
            bas = T.basis(k); name = f'm{cnt[0]}'; cnt[0] += 1
            sb = regs[src]; nb = len(sb)
            vals = {}
            for c in range(1 << nb):
                x = 0
                for j in range(nb):
                    if (c >> j) & 1: x ^= sb[j]
                vals[c] = GF2Lin(bas).coords(T.inv(x) if x else 0)
            # ANF of each output bit
            anf = {}
            for ob in range(k):
                tab = [(vals[c] >> ob) & 1 for c in range(1 << nb)]
                for i in range(nb):
                    for c in range(1 << nb):
                        if (c >> i) & 1: tab[c] ^= tab[c ^ (1 << i)]
                for c in range(1 << nb):
                    if tab[c]: anf.setdefault(c, 0); anf[c] ^= 1 << ob
            lin = []; terms = []
            for mono, ov in anf.items():
                bits = [j for j in range(nb) if (mono >> j) & 1]
                assert len(bits) <= 2 and mono != 0, 'base inverse not quadratic'
                if len(bits) == 1: lin.append((src, 1 << bits[0], ov))
                else: terms.append((src, 1 << bits[0], src, 1 << bits[1], ov))
            regs[name] = bas
            steps.append((name, bas, lin, terms, []))
            name2 = f'zm{cnt[0]}'; cnt[0] += 1
            regs[name2] = bas
            steps.append((name2, bas, [], [], [(name, 1 << j, 1 << j) for j in range(k)]))
            return name2
        h = k // 2; Kb = T.basis(h); Lk = T.basis(k)
        q = 1 << h
        beta = next(b for b in T.elems(k) if b ^ T.pow(b, q) == 1)
        gamma = T.mul(beta, T.pow(beta, q))
        big = Kb + [T.mul(b, beta) for b in Kb]
        lin_c = GF2Lin(big)
        def comp(x, i):
            c = lin_c.coords(x); v = 0
            for a in range(h):
                if (c >> (i * h + a)) & 1: v ^= Kb[a]
            return v
        sub = T.mul_alg(h)
        sb = regs[src]
        def form(fK, which):                # functional fK(component) on src register: which 0 -> x0, 1 -> x1, 2 -> x0+x1
            m = 0
            for j, bv in enumerate(sb):
                c0, c1 = comp(bv, 0), comp(bv, 1)
                val = {0: c0, 1: c1, 2: c0 ^ c1}[which]
                if popc(fK & val): m |= 1 << j
            return m
        # N = x0 (x0 + x1) + gamma x1^2
        nname = f'N{cnt[0]}'; cnt[0] += 1
        terms = [(src, form(f, 0), src, form(g, 2), outv(o, Kb)) for f, g, o in sub]
        lin = []
        for j, bv in enumerate(sb):
            x1 = comp(bv, 1); v = T.mul(gamma, T.mul(x1, x1))
            if v: lin.append((src, 1 << j, outv(v, Kb)))
        regs[nname] = Kb
        steps.append((nname, Kb, lin, terms, []))
        w = rec(nname, h)
        # y = (x0 + x1) w + (x1 w) beta, output in the basis of src (same space as x)
        yname = f'y{cnt[0]}'; cnt[0] += 1
        wb = regs[w]
        def wform(fK):
            m = 0
            for j, bv in enumerate(wb):
                if popc(fK & bv): m |= 1 << j
            return m
        ybasis = sb
        terms = []
        for f, g, o in sub:
            terms.append((src, form(f, 2), w, wform(g), outv(o, ybasis)))
            terms.append((src, form(f, 1), w, wform(g), outv(T.mul(o, beta), ybasis)))
        regs[yname] = ybasis
        steps.append((yname, ybasis, [], terms, []))
        return yname
    y = rec('x', k)
    return steps, y


def eval_plan(T, steps, x, z, xbasis):
    """classical evaluation (values as L elements) for checking."""
    lins = {}
    vals = {'x': GF2Lin(xbasis).coords(x)}
    for name, basis, lin, terms, zt in steps:
        v = 0
        for src, f, ov in lin:
            if popc(f & vals[src]): v ^= ov
        for sa, fa, sb, fb, ov in terms:
            if popc(fa & vals[sa]) & popc(fb & vals[sb]): v ^= ov
        for src, f, ov in zt:
            if z and popc(f & vals[src]): v ^= ov
        vals[name] = v
    return vals


def plan_cost(steps):
    return sum(len(t) + len(zt) for _, _, _, t, zt in steps)


if __name__ == '__main__':
    import sys, os
    sys.path[:0] = [os.path.join(sys.argv[1], 'kickmix'), os.path.dirname(os.path.abspath(__file__))]
    import kickmix as km
    for B in [4, 6, 8, 12]:
        F = km.GF2Field(B); T = Tower(B, F.mul)
        alg = T.mul_alg(B)
        xb = [1 << i for i in range(B)]
        steps, y = build_inverse_plan(T, xb, B)
        bad = 0
        xs = range(1 << B) if B <= 8 else list(range(0, 1 << B, 7)) + [0, 1, (1 << B) - 1]
        for x in xs:
            for z in (0, 1):
                vals = eval_plan(T, steps, x, z, xb)
                yv = 0
                for j in range(B):
                    if (vals[y] >> j) & 1: yv ^= xb[j]
                want = T.inv(x) if (x and z) else 0
                if yv != want: bad += 1
        print(f'B={B}: mul rank {len(alg)}, inverse ANDs {plan_cost(steps)}, steps {[s[0] for s in steps]}, '
              f'mismatches {bad} over {len(xs)*2}')
