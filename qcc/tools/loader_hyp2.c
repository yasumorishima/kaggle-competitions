/* own code (12-07, kaggle-notes #23): hyperplane search v2 for type-B loaders (driver: loader_hyp2.py).
   H = V + planted (dim n_H), spanned by its zero-waste pairs. Look for a functional f != 0 on H/V (w bits) such that the
   pairs with both elements in ker f span a space of dim n_H - 1 (then r = (n_H - 1)/2 if a parity basis exists).
   Objective: GF(2) rank of the inside elements (256-bit vectors), tie-break by the number of inside pairs.
   Sampling: information-set f (forced random pairs), then hill climbing on f by single-coordinate flips.
   Input: n w nH, then n lines "u v e1[4] e2[4]" (hex). Output: best f's with rank and count.
   build: gcc -O2 -o loader_hyp2 loader_hyp2.c ; run: ./loader_hyp2 iters seed < in.txt */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef uint64_t u64;
static u64 rs; static u64 rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static int n, w, nH; static u64 *U, *Vv, (*E)[8];
static int par(u64 x) { return __builtin_parityll(x); }
static int top(const u64 *v) { for (int k = 3; k >= 0; k--) if (v[k]) return 64 * k + 63 - __builtin_clzll(v[k]); return -1; }
static int rank_of(u64 f, int *cnt) {
    static u64 piv[256][4]; static char has[256]; memset(has, 0, sizeof has); int r = 0, c = 0;
    for (int i = 0; i < n; i++) {
        if (par(f & U[i]) || par(f & Vv[i])) continue;
        c++;
        for (int s = 0; s < 2; s++) {
            u64 x[4]; memcpy(x, E[i] + 4 * s, 32);
            int h;
            while ((h = top(x)) >= 0 && has[h]) for (int k = 0; k < 4; k++) x[k] ^= piv[h][k];
            if (h >= 0) { memcpy(piv[h], x, 32); has[h] = 1; r++; }
        }
    }
    *cnt = c; return r;
}
static u64 sample_f(int *ord) {
    for (int i = n - 1; i > 0; i--) { int j = rnd() % (i + 1); int t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
    u64 piv[64] = {0}; int rank = 0;
    for (int t = 0; t < n && rank < w - 1; t++) {
        int i = ord[t]; u64 a = U[i], b = Vv[i], P[64]; memcpy(P, piv, sizeof P); int rk = rank;
        u64 xs[2] = {a, b};
        for (int s = 0; s < 2; s++) { u64 x = xs[s]; for (int h = w - 1; h >= 0; h--) if ((x >> h & 1) && P[h]) x ^= P[h];
            if (x) { P[63 - __builtin_clzll(x)] = x; rk++; } }
        if (rk > w - 1) continue;
        memcpy(piv, P, sizeof P); rank = rk;
    }
    if (rank != w - 1) return 0;
    for (int h = 0; h < w; h++) if (piv[h]) for (int g = h + 1; g < w; g++) if (piv[g] && (piv[g] >> h & 1)) piv[g] ^= piv[h];
    int c = -1; for (int h = 0; h < w; h++) if (!piv[h]) { c = h; break; }
    u64 f = 1ULL << c; for (int h = 0; h < w; h++) if (piv[h] && (piv[h] >> c & 1)) f |= 1ULL << h;
    return f;
}
int main(int argc, char **argv) {
    long iters = atol(argv[1]); rs = 88172645463325252ULL ^ (u64)atol(argv[2]) * 0x9E3779B97F4A7C15ULL;
    if (scanf("%d %d %d", &n, &w, &nH) != 3) return 1;
    U = malloc(n * 8); Vv = malloc(n * 8); E = malloc(n * sizeof *E); int *ord = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) { if (scanf("%lx %lx", &U[i], &Vv[i]) != 2) return 1; for (int k = 0; k < 8; k++) if (scanf("%lx", &E[i][k]) != 1) return 1; ord[i] = i; }
    int best = -1, bestc = 0; u64 bestf = 0;
    for (long it = 0; it < iters; it++) {
        u64 f = (it & 1) ? sample_f(ord) : (rnd() & ((w == 64) ? ~0ULL : ((1ULL << w) - 1)));
        if (!f) continue;
        int c, r = rank_of(f, &c);
        for (int improved = 1; improved; ) {          /* hill climb on single coordinate flips */
            improved = 0;
            for (int b = 0; b < w; b++) {
                u64 g = f ^ (1ULL << b); if (!g) continue;
                int c2, r2 = rank_of(g, &c2);
                if (r2 > r || (r2 == r && c2 > c)) { f = g; r = r2; c = c2; improved = 1; }
            }
        }
        if (r > best || (r == best && c > bestc)) { best = r; bestc = c; bestf = f; fprintf(stderr, "it %ld rank %d/%d count %d\n", it, r, nH - 1, c); }
        if (r == nH - 1) printf("%lx %d %d\n", f, r, c);
    }
    printf("BEST %lx %d %d\n", bestf, best, bestc); return 0;
}
