/* own code (12-07, kaggle-notes #23): fast planting search for the type-B ANGLE_k loaders (driver: loader_plant.py).
   Model (loader_tdec.py): V = span of the 151 bank slices (35 x 7 matrices); Q = Full/V (94 dims); phi(z (x) q) = sum of
   the images of e_o (x) e_c. Planted products (z, a, b) put z(x)a, z(x)b into H = V + T. A zero-waste pair is a plane {a, b}
   and z with z(x)a, z(x)b in H. deficit = dim H - dim span(planted + all zero-waste pairs). Goal: waste = dim T = target
   and deficit 0 (then r = (151 + target) / 2 if a parity basis exists; checked by the driver).
   Input: line 1: nq(=94) target nstart steps_local ; then 245 lines "o c hex94" (images); then nstart lines "z a b" (start).
   Output lines "SOL d z a b z a b ..." for deficit-0 plantings at the target waste; "BEST deficit" progress on stderr.
   build: gcc -O3 -march=native -o loader_plant loader_plant.c ; run: ./loader_plant seed seconds mode < in.txt
   mode 0: start from the given products (drop some at random), greedy + swaps ; mode 1: from scratch. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
typedef uint64_t u64;
typedef unsigned __int128 u128;
#define NO 35
#define NQ 128
static u64 rs; static u64 rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static u128 BASE[NO][7];             /* phi(e_o (x) e_c) in Q coords (94 bits) */
static int target, nstart, steps_local;
static u64 SZ[256]; static int SA[256], SB[256];
typedef struct { u64 z; int a, b; } prod;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int hb128(u128 x) { u64 h = (u64)(x >> 64); return h ? 127 - __builtin_clzll(h) : 63 - __builtin_clzll((u64)x); }
/* T echelon (pivot by top bit) */
typedef struct { u128 piv[128]; int has[128]; int dim; } span128;
static u128 red_full(const span128 *S, u128 x) { for (int h = 127; h >= 0; h--) if (S->has[h] && ((x >> h) & 1)) x ^= S->piv[h]; return x; }
static int add128(span128 *S, u128 x) { x = red_full(S, x); if (!x) return 0; int h = hb128(x); S->piv[h] = x; S->has[h] = 1; S->dim++; return 1; }
static u128 img(u64 z, int q, u128 R[NO][7]) { u128 v = 0; for (int o = 0; o < NO; o++) if (z >> o & 1) for (int c = 0; c < 7; c++) if (q >> c & 1) v ^= R[o][c]; return v; }
/* 245-bit element echelon */
typedef struct { u64 v[4]; } e256;
static e256 PIV[256]; static int HAS[256], RANK;
static int topb(const u64 *v) { for (int k = 3; k >= 0; k--) if (v[k]) return 64 * k + 63 - __builtin_clzll(v[k]); return -1; }
static void eadd(u64 z, int q) {
    if (!z || !q) return;
    u64 x[4] = {0, 0, 0, 0};
    for (int o = 0; o < NO; o++) if (z >> o & 1) for (int c = 0; c < 7; c++) if (q >> c & 1) { int b = o * 7 + c; x[b >> 6] ^= 1ULL << (b & 63); }
    int h;
    while ((h = topb(x)) >= 0 && HAS[h]) for (int k = 0; k < 4; k++) x[k] ^= PIV[h].v[k];
    if (h >= 0) { for (int k = 0; k < 4; k++) PIV[h].v[k] = x[k]; HAS[h] = 1; RANK++; }
}
static int PA[3000], PB[3000], NP;
static u128 IM[NQ][NO];               /* images mod T of e_o (x) q */
static int KD[NQ]; static u64 KB[NQ][NO]; /* kernels Z_q(H) */
/* robust kernel: plain Gaussian elimination over 256-bit rows (a | b<<128 split as 2 u128) */
static int kernel_g(const u128 *A, const u128 *B, u64 *out) {
    u128 ra[NO], rb[NO]; u64 tg[NO]; int n = 0, nk = 0;
    u128 Pa[256], Pb[256]; u64 Pt[256]; char has[256]; memset(has, 0, sizeof has);
    for (int o = 0; o < NO; o++) {
        u128 a = A[o], b = B ? B[o] : 0; u64 t = 1ULL << o;
        while (a || b) {
            int key = b ? 128 + hb128(b) : hb128(a);
            if (!has[key]) { Pa[key] = a; Pb[key] = b; Pt[key] = t; has[key] = 1; break; }
            a ^= Pa[key]; b ^= Pb[key]; t ^= Pt[key];
        }
        if (!a && !b) out[nk++] = t;
    }
    (void)ra; (void)rb; (void)tg; (void)n;
    return nk;
}
static span128 T; static int W;
static void rebuild(prod *P, int m) {
    memset(&T, 0, sizeof T);
    for (int i = 0; i < m; i++) { add128(&T, img(P[i].z, P[i].a, BASE)); add128(&T, img(P[i].z, P[i].b, BASE)); }
    W = T.dim;
    static u128 R[NO][7];
    for (int o = 0; o < NO; o++) for (int c = 0; c < 7; c++) R[o][c] = red_full(&T, BASE[o][c]);
    for (int q = 1; q < NQ; q++) for (int o = 0; o < NO; o++) { u128 v = 0; for (int c = 0; c < 7; c++) if (q >> c & 1) v ^= R[o][c]; IM[q][o] = v; }
    for (int q = 1; q < NQ; q++) KD[q] = kernel_g(IM[q], NULL, KB[q]);
}
static int deficit(prod *P, int m) {    /* requires rebuild(P, m) */
    memset(HAS, 0, sizeof HAS); RANK = 0;
    for (int i = 0; i < m; i++) { eadd(P[i].z, P[i].a); eadd(P[i].z, P[i].b); }
    u64 ker[NO];
    for (int p = 0; p < NP; p++) {
        int a = PA[p], b = PB[p];
        if (!KD[a] || !KD[b]) continue;   /* z must be in Z_a and Z_b */
        int nk = kernel_g(IM[a], IM[b], ker);
        for (int t = 0; t < nk; t++) { eadd(ker[t], a); eadd(ker[t], b); }
    }
    return 151 + W - RANK;
}
static int pick_q_weighted(void) {
    int tot = 0; for (int q = 1; q < NQ; q++) tot += KD[q] * KD[q];
    if (!tot) return 1 + rnd() % 127;
    int r = rnd() % tot; for (int q = 1; q < NQ; q++) { r -= KD[q] * KD[q]; if (r < 0) return q; }
    return 127;
}
static u64 rand_in(int q) { u64 z = 0; while (!z) { for (int t = 0; t < KD[q]; t++) if (rnd() & 1) z ^= KB[q][t]; } return z; }
static prod gen(int room) {
    prod p; int typ = rnd() % 4;
    if (room >= 2 && typ == 0) {             /* waste-2: random z on two heavy low vectors */
        p.a = pick_q_weighted(); do p.b = pick_q_weighted(); while (p.b == p.a); p.z = rnd() & ((1ULL << NO) - 1);
    } else if (typ == 1 || typ == 0) {        /* waste-1: z in Z_a, b heavy */
        p.a = pick_q_weighted(); while (!KD[p.a]) p.a = 1 + rnd() % 127; p.z = rand_in(p.a); do p.b = pick_q_weighted(); while (p.b == p.a);
    } else {                                  /* waste-1: z in Z_a, b anything */
        p.a = pick_q_weighted(); while (!KD[p.a]) p.a = 1 + rnd() % 127; p.z = rand_in(p.a); do p.b = 1 + rnd() % 127; while (p.b == p.a);
    }
    return p;
}
static void print_sol(prod *P, int m, int d) {
    printf("SOL %d %d", d, W); for (int i = 0; i < m; i++) printf(" %lx %d %d", P[i].z, P[i].a, P[i].b); printf("\n"); fflush(stdout);
}
int main(int argc, char **argv) {
    rs = 0x9E3779B97F4A7C15ULL * (u64)(atol(argv[1]) + 7); double tend = now() + atof(argv[2]); int mode = atoi(argv[3]);
    int nq; if (scanf("%d %d %d %d", &nq, &target, &nstart, &steps_local) != 4) return 1;
    for (int i = 0; i < NO * 7; i++) { int o, c; char hx[64]; if (scanf("%d %d %63s", &o, &c, hx) != 3) return 1;
        u128 v = 0; for (char *s = hx; *s; s++) { int d = (*s <= '9') ? *s - '0' : (*s | 32) - 'a' + 10; v = (v << 4) | d; } BASE[o][c] = v; }
    for (int i = 0; i < nstart; i++) if (scanf("%lx %d %d", &SZ[i], &SA[i], &SB[i]) != 3) return 1;
    NP = 0; for (int a = 1; a < 128; a++) for (int b = a + 1; b < 128; b++) if ((a ^ b) > b) { PA[NP] = a; PB[NP] = b; NP++; }
    int bestd = 1 << 30; long evals = 0; int restarts = 0;
    prod P[64], C[64];
    { int m = 0; for (int i = 0; i < nstart; i++) { P[m].z = SZ[i]; P[m].a = SA[i]; P[m].b = SB[i]; m++; }
      rebuild(P, m); fprintf(stderr, "[%s] start set: %d products, waste %d, deficit %d\n", argv[1], m, W, deficit(P, m)); }
    while (now() < tend) {
        int m = 0; restarts++;
        if (mode == 0) { int keep = nstart - (int)(rnd() % 4); for (int i = 0; i < keep; i++) { P[m].z = SZ[i]; P[m].a = SA[i]; P[m].b = SB[i]; m++; }
            /* drop a few random ones */
            int drop = 1 + rnd() % 3; for (int t = 0; t < drop && m > 1; t++) { int i = rnd() % m; P[i] = P[--m]; } }
        rebuild(P, m);
        while (W > target && m > 0) { int i = rnd() % m; P[i] = P[--m]; rebuild(P, m); }
        int d = deficit(P, m); evals++;
        /* greedy growth to the target waste */
        while (W < target && now() < tend) {
            int room = target - W; prod bp; int bd = 1 << 30, bw = 0;
            for (int t = 0; t < 40; t++) {
                prod c = gen(room); memcpy(C, P, m * sizeof(prod)); C[m] = c;
                rebuild(C, m + 1); if (W > target) { rebuild(P, m); continue; }
                int dd = deficit(C, m + 1); evals++; int ww = W;
                /* score: deficit per waste used, prefer low deficit */
                if (dd < bd || (dd == bd && ww < bw)) { bd = dd; bp = c; bw = ww; }
                rebuild(P, m);
            }
            if (bd == 1 << 30) break;
            P[m++] = bp; rebuild(P, m); d = deficit(P, m); evals++;
        }
        if (W != target) continue;
        /* local swaps at the target waste */
        for (int it = 0; it < steps_local && d > 0 && now() < tend; it++) {
            int i = rnd() % m; prod old = P[i]; P[i] = P[--m]; rebuild(P, m);
            int room = target - W; prod c = gen(room); P[m++] = c; rebuild(P, m);
            int dd = (W == target) ? deficit(P, m) : (1 << 30); evals++;
            if (dd <= d) d = dd; else { P[m - 1] = old; /* restore order not needed */ rebuild(P, m); }
            if (d == 0) break;
        }
        if (d < bestd) { bestd = d; fprintf(stderr, "[%s] restart %d evals %ld best deficit %d (m %d)\n", argv[1], restarts, evals, d, m); }
        if (d == 0) print_sol(P, m, d);
    }
    fprintf(stderr, "[%s] done: restarts %d evals %ld best %d\n", argv[1], restarts, evals, bestd);
    printf("BEST %d\n", bestd); return 0;
}
