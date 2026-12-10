/* own code (12-07, kaggle-notes #23): two-subspace cover test for the type-B loader search (loader_k0two.py).
   Input (stdin): e* (hex), then n lines "a b d v1 .. vd" (hex vectors, <= 64 bits): subspaces Im_i.
   Output: every pair (i, j), i < j (j in this worker's stride), with e* in Im_i + Im_j, as "ai bi aj bj".
   build: gcc -O2 -o loader_pair2 loader_pair2.c ; run: ./loader_pair2 worker nworkers < im.txt */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
typedef uint64_t u64;
#define MAXN 20000
static int A[MAXN], B[MAXN], D[MAXN]; static u64 Vs[MAXN][36]; static u64 P[MAXN][64];
static u64 red(const u64 *piv, u64 v) { while (v) { int h = 63 - __builtin_clzll(v); if (!piv[h]) break; v ^= piv[h]; } return v; }
int main(int argc, char **argv) {
    int wk = atoi(argv[1]), nw = atoi(argv[2]); u64 e; if (scanf("%lx", &e) != 1) return 1;
    int n = 0;
    while (n < MAXN && scanf("%d %d %d", &A[n], &B[n], &D[n]) == 3) {
        for (int t = 0; t < D[n]; t++) if (scanf("%lx", &Vs[n][t]) != 1) return 1;
        for (int h = 0; h < 64; h++) P[n][h] = 0;
        for (int t = 0; t < D[n]; t++) { u64 v = red(P[n], Vs[n][t]); if (v) P[n][63 - __builtin_clzll(v)] = v; }
        n++;
    }
    long hits = 0;
    for (int i = wk; i < n; i += nw) {
        u64 ei = red(P[i], e); if (!ei) { printf("SINGLE %d %d\n", A[i], B[i]); continue; }
        for (int j = i + 1; j < n; j++) {
            u64 piv[64]; for (int h = 0; h < 64; h++) piv[h] = P[i][h];
            for (int t = 0; t < D[j]; t++) { u64 v = red(piv, Vs[j][t]); if (v) piv[63 - __builtin_clzll(v)] = v; }
            if (!red(piv, ei)) { printf("%d %d %d %d\n", A[i], B[i], A[j], B[j]); hits++; }
        }
    }
    fprintf(stderr, "worker %d: %ld hits\n", wk, hits); return 0;
}
