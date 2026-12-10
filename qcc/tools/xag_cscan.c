// own code (12-10, kaggle-notes #23): exhaustive output-mask scan for the separable bank x low pair cover (xag_synth.py).
// For every nonzero mask c over the z-dim output span: col1[x] = sum_{o in c} img1[o][x] (images of e_o (x) e_x modulo
// V+S), col0[x] the same modulo S. A product with mask c can add r0 - r1 new useful elements (r = rank of the 15 columns):
// L1_c = {lam : c(x)lam in V+S} has dim nx - r1, L0_c = {lam : c(x)lam in S} has dim nx - r0.
// Returns the gain histogram and up to K masks of the best gain. Gray-code order, OpenMP over 2^z / T ranges.
// build: gcc -O3 -march=native -fopenmp -shared -fPIC xag_cscan.c -o xag_cscan.so
#include <stdint.h>
#include <string.h>
#include <omp.h>
#define MW 8
static int rank_cols(const uint64_t *cols, int nx, int nw) {
    uint64_t pv[16][MW]; int pp[16]; int r = 0;
    for (int x = 0; x < nx; x++) {
        uint64_t v[MW]; memcpy(v, cols + x * nw, nw * 8);
        for (int i = 0; i < r; i++) if (v[pp[i] >> 6] >> (pp[i] & 63) & 1) for (int w = 0; w < nw; w++) v[w] ^= pv[i][w];
        int p = -1;
        for (int w = 0; w < nw && p < 0; w++) if (v[w]) p = w * 64 + __builtin_ctzll(v[w]);
        if (p >= 0) { memcpy(pv[r], v, nw * 8); pp[r++] = p; }
    }
    return r;
}
// img: [z][nx][nw]; hist[16]; best: up to K masks with gain == *bestgain
int cscan(int z, int nx, int nw, const uint64_t *img1, const uint64_t *img0, long long *hist, uint32_t *best, int K, int *nbest) {
    int T = omp_get_max_threads(); long long N = 1LL << z;
    int gbest = 0; *nbest = 0;
    for (int i = 0; i < 16; i++) hist[i] = 0;
    #pragma omp parallel
    {
        int t = omp_get_thread_num(); long long lo = N * t / T, hi = N * (t + 1) / T; if (lo == 0) lo = 1;
        long long h[16] = {0}; uint64_t c1[16 * MW], c0[16 * MW];
        uint32_t g = (uint32_t)(lo ^ (lo >> 1));
        memset(c1, 0, sizeof c1); memset(c0, 0, sizeof c0);
        for (int o = 0; o < z; o++) if (g >> o & 1)
            for (int x = 0; x < nx; x++) for (int w = 0; w < nw; w++) {
                c1[x * nw + w] ^= img1[(o * nx + x) * nw + w]; c0[x * nw + w] ^= img0[(o * nx + x) * nw + w]; }
        for (long long i = lo; i < hi; i++) {
            if (i > lo) {
                int o = __builtin_ctzll(i); g ^= 1u << o;
                for (int x = 0; x < nx; x++) for (int w = 0; w < nw; w++) {
                    c1[x * nw + w] ^= img1[(o * nx + x) * nw + w]; c0[x * nw + w] ^= img0[(o * nx + x) * nw + w]; }
            }
            int r1 = rank_cols(c1, nx, nw); int gain = 0;
            if (r1 < nx) gain = rank_cols(c0, nx, nw) - r1;
            h[gain]++;
            if (gain > 0 && gain >= gbest) {
                #pragma omp critical
                {
                    if (gain > gbest) { gbest = gain; *nbest = 0; }
                    if (gain == gbest && *nbest < K) best[(*nbest)++] = g;
                }
            }
        }
        #pragma omp critical
        for (int j = 0; j < 16; j++) hist[j] += h[j];
    }
    return gbest;
}
