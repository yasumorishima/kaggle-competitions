/* own code (12-06, kaggle-notes #23): hyperplane search for loader_tdec.py 'hyper' (type-B loaders).
   Input (stdin): n w, then n lines "u v" (hex, w-bit coordinates of the two elements of a zero-waste pair modulo V).
   Find nonzero f in GF(2)^w maximizing #{i : f.u_i = f.v_i = 0} by information-set sampling: take pairs in random
   order into an echelon basis while the rank stays <= w-1; at rank w-1, f = the unique nonzero annihilator.
   Output: the best K functionals (hex) with their counts.
   build: gcc -O2 -o loader_hyp loader_hyp.c ; run: ./loader_hyp iters seed < pairs.txt */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
typedef uint64_t u64;
static u64 rng_s;
static u64 rnd(void) { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return rng_s; }
static int par(u64 x) { return __builtin_parityll(x); }
int main(int argc, char **argv) {
    long iters = atol(argv[1]); rng_s = 88172645463325252ULL ^ (u64)atol(argv[2]) * 0x9E3779B97F4A7C15ULL;
    int n, w; if (scanf("%d %d", &n, &w) != 2) return 1;
    u64 *U = malloc(n * 8), *V = malloc(n * 8); int *ord = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) if (scanf("%lx %lx", &U[i], &V[i]) != 2) return 1;
    for (int i = 0; i < n; i++) ord[i] = i;
    int best = 0; u64 bestf[16]; int bestc[16]; int nb = 0;
    for (long it = 0; it < iters; it++) {
        for (int i = n - 1; i > 0; i--) { int j = rnd() % (i + 1); int t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
        u64 piv[64] = {0}; int rank = 0;
        for (int t = 0; t < n && rank < w - 1; t++) {
            int i = ord[t]; u64 a = U[i], b = V[i];
            /* reduce both */
            for (int h = w - 1; h >= 0; h--) if ((a >> h & 1) && piv[h]) a ^= piv[h];
            for (int h = w - 1; h >= 0; h--) if ((b >> h & 1) && piv[h]) b ^= piv[h];
            int ga = a != 0;
            u64 b2 = b;
            if (ga) { int h = 63 - __builtin_clzll(a); if ((b2 >> h) & 1) b2 ^= a; }
            for (int h = w - 1; h >= 0; h--) if ((b2 >> h & 1) && piv[h]) b2 ^= piv[h];
            int gb = b2 != 0;
            if (rank + ga + gb > w - 1) continue;
            if (ga) { int h = 63 - __builtin_clzll(a); piv[h] = a; rank++; }
            if (gb) { for (int h = w - 1; h >= 0; h--) if ((b2 >> h & 1) && piv[h]) b2 ^= piv[h];
                      if (b2) { int h = 63 - __builtin_clzll(b2); piv[h] = b2; rank++; } }
        }
        if (rank != w - 1) continue;
        /* full reduction to RREF, find the free column c, f_c = 1, f_p = row_p[c] */
        for (int h = 0; h < w; h++) if (piv[h]) for (int g = h + 1; g < w; g++) if (piv[g] && (piv[g] >> h & 1)) piv[g] ^= piv[h];
        int c = -1; for (int h = 0; h < w; h++) if (!piv[h]) { c = h; break; }
        u64 f = 1ULL << c; for (int h = 0; h < w; h++) if (piv[h] && (piv[h] >> c & 1)) f |= 1ULL << h;
        int cnt = 0; for (int i = 0; i < n; i++) cnt += !par(f & U[i]) && !par(f & V[i]);
        if (cnt > best || (nb < 16 && cnt >= best - 3)) {
            int dup = 0; for (int q = 0; q < nb; q++) if (bestf[q] == f) dup = 1;
            if (!dup) {
                if (nb < 16) { bestf[nb] = f; bestc[nb] = cnt; nb++; }
                else { int mn = 0; for (int q = 1; q < nb; q++) if (bestc[q] < bestc[mn]) mn = q; if (cnt > bestc[mn]) { bestf[mn] = f; bestc[mn] = cnt; } }
                if (cnt > best) { best = cnt; fprintf(stderr, "it %ld best %d\n", it, best); }
            }
        }
    }
    for (int q = 0; q < nb; q++) printf("%lx %d\n", bestf[q], bestc[q]);
    return 0;
}
