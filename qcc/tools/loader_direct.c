/* own code (12-07, kaggle-notes #23): direct solver for the type-B ANGLE_k loaders (driver: loader_direct.py).
   Problem (loader_tdec.py): the tensor R (35 outputs x 151 bank differences x 7 low columns) must be a sum of r terms
   z_i (x) M_i with M_i a rank-2 (151 x 7) matrix whose rows lie in a plane P_i = {a, b, a^b} of low vectors; equivalently
   V (span of the 151 bank slices, 35 x 7 matrices) lies in W = sum_i z_i (x) P_i. Here r = (151 + waste) / 2 where
   waste = dim(W + V) - 151.
   Method (NOT started from a frontier planting): build W + V = H = V + T from scratch by planting products, guided by the
   intrinsic rank-2 structure of V (families (a, b, z1, z2) with z1(x)a + z2(x)b in V: planting z1(x)a makes z2(x)b free),
   greedy on the span of all zero-waste pairs of H, then swaps at the target waste; at deficit 0 a parity basis
   (matroid parity heuristic: greedy + plateau swaps) is searched among the zero-waste pairs, starting from the planted
   products. Every restart is deterministic in (seed, restart index). A solution with r <= rmax is written at once to
   <outprefix>_<restart>.json.
   Input (stdin): "target rmax nfam nstart drop k" (drop < 0: drop a random 1..|drop| start products per restart) ; 245 lines "o c hex94" (images of e_o (x) e_c in Full/V);
   nfam lines "a b d z1 z2 ... (d pairs, hex)" ; nstart lines "z a b" (optional start, perturbed by dropping `drop`).
   Output (stdout): "R <restart> <deficit> <m> <waste> <t>" per restart, "SOL <restart> <r> <file>" per solution.
   build: gcc -O3 -march=native -o loader_direct loader_direct.c ; run: ./loader_direct seed seconds outprefix < in */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
typedef uint64_t u64;
typedef unsigned __int128 u128;
#define NO 35
#define NQ 128
static u64 rs;
static u64 rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void seed_rng(u64 a, u64 b) { rs = 0x9E3779B97F4A7C15ULL * (a + 1) ^ 0xD1B54A32D192ED03ULL * (b + 7); if (!rs) rs = 1; for (int i = 0; i < 20; i++) rnd(); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int hb128(u128 x) { u64 h = (u64)(x >> 64); return h ? 127 - __builtin_clzll(h) : 63 - __builtin_clzll((u64)x); }
static u128 BASE[NO][7];
typedef struct { u64 z; int a, b; } prod;
/* ---- T (waste space) in Q = Full/V coordinates ---- */
typedef struct { u128 piv[128]; char has[128]; int dim; } span128;
static u128 red_full(const span128 *S, u128 x) { for (int h = 127; h >= 0; h--) if (S->has[h] && ((x >> h) & 1)) x ^= S->piv[h]; return x; }
static int add128(span128 *S, u128 x) { x = red_full(S, x); if (!x) return 0; int h = hb128(x); S->piv[h] = x; S->has[h] = 1; S->dim++; return 1; }
static u128 img(u64 z, int q) { u128 v = 0; for (int o = 0; o < NO; o++) if (z >> o & 1) for (int c = 0; c < 7; c++) if (q >> c & 1) v ^= BASE[o][c]; return v; }
static span128 T; static int W;
static u128 IM[NQ][NO]; static int KD[NQ]; static u64 KB[NQ][NO];
static int kernel_g(const u128 *A, const u128 *B, u64 *out) {
    u128 Pa[256], Pb[256]; u64 Pt[256]; char has[256]; memset(has, 0, sizeof has); int nk = 0;
    for (int o = 0; o < NO; o++) {
        u128 a = A[o], b = B ? B[o] : 0; u64 t = 1ULL << o;
        while (a || b) {
            int key = b ? 128 + hb128(b) : hb128(a);
            if (!has[key]) { Pa[key] = a; Pb[key] = b; Pt[key] = t; has[key] = 1; break; }
            a ^= Pa[key]; b ^= Pb[key]; t ^= Pt[key];
        }
        if (!a && !b) out[nk++] = t;
    }
    return nk;
}
static void rebuild(const prod *P, int m) {
    memset(&T, 0, sizeof T);
    for (int i = 0; i < m; i++) { add128(&T, img(P[i].z, P[i].a)); add128(&T, img(P[i].z, P[i].b)); }
    W = T.dim;
    static u128 R[NO][7];
    for (int o = 0; o < NO; o++) for (int c = 0; c < 7; c++) R[o][c] = red_full(&T, BASE[o][c]);
    for (int q = 1; q < NQ; q++) for (int o = 0; o < NO; o++) { u128 v = 0; for (int c = 0; c < 7; c++) if (q >> c & 1) v ^= R[o][c]; IM[q][o] = v; }
    for (int q = 1; q < NQ; q++) KD[q] = kernel_g(IM[q], NULL, KB[q]);
}
/* ---- 245-bit element spans ---- */
typedef struct { u64 v[4]; } e256;
typedef struct { e256 piv[256]; char has[256]; int rank; } espan;
static int topb(const u64 *v) { for (int k = 3; k >= 0; k--) if (v[k]) return 64 * k + 63 - __builtin_clzll(v[k]); return -1; }
static void elem(u64 z, int q, u64 *x) { x[0] = x[1] = x[2] = x[3] = 0; for (int o = 0; o < NO; o++) if (z >> o & 1) for (int c = 0; c < 7; c++) if (q >> c & 1) { int b = o * 7 + c; x[b >> 6] ^= 1ULL << (b & 63); } }
static int ered(const espan *S, u64 *x) { int h; while ((h = topb(x)) >= 0 && S->has[h]) for (int k = 0; k < 4; k++) x[k] ^= S->piv[h].v[k]; return h; }
static int eadd_vec(espan *S, u64 *x) { int h = ered(S, x); if (h < 0) return 0; memcpy(S->piv[h].v, x, 32); S->has[h] = 1; S->rank++; return 1; }
static int eadd(espan *S, u64 z, int q) { if (!z || !q) return 0; u64 x[4]; elem(z, q, x); return eadd_vec(S, x); }
static int PA[3000], PB[3000], NP;
static espan ES; static int POOLK, SUMKD;
static int deficit(const prod *P, int m) {   /* after rebuild(P, m) */
    memset(&ES, 0, sizeof ES);
    for (int i = 0; i < m; i++) { eadd(&ES, P[i].z, P[i].a); eadd(&ES, P[i].z, P[i].b); }
    u64 ker[NO]; POOLK = 0; SUMKD = 0; for (int q = 1; q < NQ; q++) SUMKD += KD[q];
    for (int p = 0; p < NP; p++) {
        int a = PA[p], b = PB[p]; if (!KD[a] || !KD[b]) continue;
        int nk = kernel_g(IM[a], IM[b], ker); POOLK += nk;
        for (int t = 0; t < nk; t++) { eadd(&ES, ker[t], a); eadd(&ES, ker[t], b); }
    }
    return 151 + W - ES.rank;
}
/* ---- rank-2 families of V ---- */
#define MAXF 4000
static int FA[MAXF], FB[MAXF], FD[MAXF]; static u64 FZ1[MAXF][8], FZ2[MAXF][8]; static int NF; static double FW[MAXF], FWT;
static int pick_q_weighted(void) {
    int tot = 0; for (int q = 1; q < NQ; q++) tot += KD[q] * KD[q];
    if (!tot) return 1 + rnd() % 127;
    int r = rnd() % tot; for (int q = 1; q < NQ; q++) { r -= KD[q] * KD[q]; if (r < 0) return q; }
    return 127;
}
static u64 rand_in(int q) { u64 z = 0; while (!z) for (int t = 0; t < KD[q]; t++) if (rnd() & 1) z ^= KB[q][t]; return z; }
static int other(int a) { int b; do b = (rnd() & 1) ? pick_q_weighted() : 1 + rnd() % 127; while (b == a); return b; }
static int gen(int room, prod *p) {
    int typ = rnd() % 8;
    if (NF && typ < 3) {                       /* rank-2 family of V: plant one side, the other side becomes free */
        double r = (rnd() >> 11) * (1.0 / 9007199254740992.0) * FWT; int f = 0; while (f < NF - 1 && r > FW[f]) { r -= FW[f]; f++; }
        u64 z1 = 0, z2 = 0; while (!z1 && !z2) for (int t = 0; t < FD[f]; t++) if (rnd() & 1) { z1 ^= FZ1[f][t]; z2 ^= FZ2[f][t]; }
        if ((rnd() & 1) && z2) { p->z = z2; p->a = FB[f]; } else if (z1) { p->z = z1; p->a = FA[f]; } else { p->z = z2; p->a = FB[f]; }
        p->b = other(p->a); return 1;
    }
    if (room >= 2 && typ == 3) { p->a = pick_q_weighted(); p->b = other(p->a); p->z = rnd() & ((1ULL << NO) - 1); return p->z != 0; }
    int a = pick_q_weighted(), tries = 0; while (!KD[a] && tries++ < 300) a = 1 + rnd() % 127;
    if (!KD[a]) return 0;
    p->a = a; p->z = rand_in(a); p->b = other(a); return 1;
}
/* ---- parity basis among the zero-waste pairs (matroid parity heuristic) ---- */
#define MAXPOOL 60000
static prod POOL[MAXPOOL]; static u64 PE[MAXPOOL][2][4]; static int NPOOL;
static void build_pool(const prod *P, int m) {
    NPOOL = 0; u64 ker[NO];
    for (int i = 0; i < m; i++) { POOL[NPOOL] = P[i]; elem(P[i].z, P[i].a, PE[NPOOL][0]); elem(P[i].z, P[i].b, PE[NPOOL][1]); NPOOL++; }
    for (int p = 0; p < NP && NPOOL < MAXPOOL - 64; p++) {
        int a = PA[p], b = PB[p]; if (!KD[a] || !KD[b]) continue;
        int nk = kernel_g(IM[a], IM[b], ker); if (!nk) continue;
        /* every kernel basis vector, plus all combinations for small kernels or 24 random ones otherwise */
        int cnt = nk <= 5 ? (1 << nk) - 1 : nk + 24;
        for (int s = 0; s < cnt && NPOOL < MAXPOOL; s++) {
            u64 z = 0;
            if (nk <= 5) { for (int t = 0; t < nk; t++) if ((s + 1) >> t & 1) z ^= ker[t]; }
            else if (s < nk) z = ker[s];
            else { for (int t = 0; t < nk; t++) if (rnd() & 1) z ^= ker[t]; }
            if (!z) continue;
            POOL[NPOOL].z = z; POOL[NPOOL].a = a; POOL[NPOOL].b = b; elem(z, a, PE[NPOOL][0]); elem(z, b, PE[NPOOL][1]); NPOOL++;
        }
    }
}
static int gain2(const espan *S, int i) {
    u64 x[4], y[4]; memcpy(x, PE[i][0], 32); memcpy(y, PE[i][1], 32);
    int h = ered(S, x); if (h < 0) return 0;
    if (ered(S, y) < 0) return 0;
    int hy; while ((hy = topb(y)) >= 0) { if (hy == h) { for (int k = 0; k < 4; k++) y[k] ^= x[k]; continue; } if (S->has[hy]) { for (int k = 0; k < 4; k++) y[k] ^= S->piv[hy].v[k]; continue; } break; }
    return hy >= 0;
}
static int CH[400]; static int NCH;
static void span_of(espan *S, const prod *P, int m) {
    memset(S, 0, sizeof *S);
    for (int i = 0; i < m; i++) { eadd(S, P[i].z, P[i].a); eadd(S, P[i].z, P[i].b); }
    for (int j = 0; j < NCH; j++) { u64 x[4]; memcpy(x, PE[CH[j]][0], 32); eadd_vec(S, x); memcpy(x, PE[CH[j]][1], 32); eadd_vec(S, x); }
}
static int parity(const prod *P, int m, int need, int iters) {   /* returns span dim reached; CH/NCH hold the pairs */
    static espan S; static int G[MAXPOOL]; NCH = 0; span_of(&S, P, m); int best = S.rank;
    static int BCH[400]; int bn = 0;
    for (int it = 0; it < iters && S.rank < need; it++) {
        int ng = 0; for (int i = 0; i < NPOOL; i++) if (gain2(&S, i)) G[ng++] = i;
        if (ng) { int i = G[rnd() % ng]; CH[NCH++] = i; u64 x[4]; memcpy(x, PE[i][0], 32); eadd_vec(&S, x); memcpy(x, PE[i][1], 32); eadd_vec(&S, x);
            if (S.rank > best) { best = S.rank; bn = NCH; memcpy(BCH, CH, NCH * sizeof(int)); } continue; }
        if (!NCH) break;
        int j = rnd() % NCH; int drop = CH[j]; CH[j] = CH[--NCH]; span_of(&S, P, m);
        ng = 0; for (int i = 0; i < NPOOL; i++) if (i != drop && gain2(&S, i)) G[ng++] = i;
        int i = ng ? G[rnd() % ng] : drop; CH[NCH++] = i; u64 x[4]; memcpy(x, PE[i][0], 32); eadd_vec(&S, x); memcpy(x, PE[i][1], 32); eadd_vec(&S, x);
    }
    if (S.rank < best) { NCH = bn; memcpy(CH, BCH, bn * sizeof(int)); return best; }
    return S.rank;
}
int main(int argc, char **argv) {
    u64 seed = (u64)atoll(argv[1]); double tend = now() + atof(argv[2]); const char *outp = argv[3];
    int target, rmax, nstart, drop, kk;
    if (scanf("%d %d %d %d %d %d", &target, &rmax, &NF, &nstart, &drop, &kk) != 6) return 1;
    for (int i = 0; i < NO * 7; i++) { int o, c; char hx[64]; if (scanf("%d %d %63s", &o, &c, hx) != 3) return 1;
        u128 v = 0; for (char *s = hx; *s; s++) { int d = (*s <= '9') ? *s - '0' : (*s | 32) - 'a' + 10; v = (v << 4) | d; } BASE[o][c] = v; }
    FWT = 0;
    for (int f = 0; f < NF; f++) { if (scanf("%d %d %d", &FA[f], &FB[f], &FD[f]) != 3) return 1; if (FD[f] > 8) FD[f] = 8;
        for (int t = 0; t < FD[f]; t++) if (scanf("%lx %lx", &FZ1[f][t], &FZ2[f][t]) != 2) return 1;
        FW[f] = (double)(1 << FD[f]); FWT += FW[f]; }
    prod S0[256]; for (int i = 0; i < nstart; i++) if (scanf("%lx %d %d", &S0[i].z, &S0[i].a, &S0[i].b) != 3) return 1;
    NP = 0; for (int a = 1; a < 128; a++) for (int b = a + 1; b < 128; b++) if ((a ^ b) > b) { PA[NP] = a; PB[NP] = b; NP++; }
    prod P[96], C[96]; long restart = 0; int nsol = 0;
    while (now() < tend && nsol < 5) {
        seed_rng(seed, restart); double t0 = now(); int m = 0;
        for (int i = 0; i < nstart; i++) P[m++] = S0[i];
        int nd = drop >= 0 ? drop : 1 + (int)(rnd() % (u64)(-drop));   /* drop < 0: random 1..|drop| per restart */
        for (int t = 0; t < nd && m > 0; t++) { int i = rnd() % m; P[i] = P[--m]; }
        rebuild(P, m); while (W > target && m > 0) { int i = rnd() % m; P[i] = P[--m]; rebuild(P, m); }
        int d = deficit(P, m);
        while (W < target && m < 90 && now() < tend) {           /* greedy growth: best pool span among 48 candidates */
            int room = target - W, W0 = W; prod bp; int found = 0; double bsc = 1e300;
            for (int t = 0; t < 48; t++) {
                prod c; if (!gen(room, &c)) continue;
                memcpy(C, P, m * sizeof(prod)); C[m] = c; rebuild(C, m + 1);
                if (W > target || W == W0) continue;   /* growth must add waste */
                int dd = deficit(C, m + 1), ww = W;
                /* score: deficit first; below percolation (no signal) the number of zero-waste pairs and of rank-1
                   elements of H per waste dimension */
                double sc = dd * 1e6 - (POOLK * 64.0 + SUMKD) / (ww - W0);
                if (sc < bsc || (sc == bsc && (rnd() & 1))) { bsc = sc; bp = c; found = 1; }
            }
            if (!found) break;
            P[m++] = bp; rebuild(P, m); d = deficit(P, m);
        }
        if (W == target) {                                         /* swaps at the target waste */
            for (int it = 0; it < 300 && d > 0 && now() < tend; it++) {
                int i = rnd() % m; prod old = P[i]; P[i] = P[m - 1]; m--; rebuild(P, m);
                prod c; if (!gen(target - W, &c)) { P[m++] = old; rebuild(P, m); continue; }
                P[m++] = c; rebuild(P, m);
                int dd = (W == target) ? deficit(P, m) : (1 << 30);
                if (dd <= d) d = dd; else { P[m - 1] = old; rebuild(P, m); }
            }
            rebuild(P, m); d = deficit(P, m);
        }
        printf("R %ld %d %d %d %.2f\n", restart, d, m, W, now() - t0); fflush(stdout);
        if (W == target && d == 0) {
            build_pool(P, m); int need = 151 + W;
            printf("DEF0 %ld", restart); for (int i = 0; i < m; i++) printf(" %lx %d %d", P[i].z, P[i].a, P[i].b); printf("\n");
            { espan Sp; memset(&Sp, 0, sizeof Sp); for (int i = 0; i < NPOOL; i++) { u64 x[4]; memcpy(x, PE[i][0], 32); eadd_vec(&Sp, x); memcpy(x, PE[i][1], 32); eadd_vec(&Sp, x); }
              printf("POOL %ld pairs %d span %d/%d\n", restart, NPOOL, Sp.rank, need); fflush(stdout); }
            for (int rep = 0; rep < 6; rep++) {
                int ms = (rep & 1) ? 0 : m;            /* even reps keep the planted products, odd reps start empty */
                int got = parity(P, ms, need, 4000);
                espan Sx; span_of(&Sx, P, ms); int r = ms + NCH;
                printf("PARITY %ld rep %d span %d/%d r %d indep %d\n", restart, rep, got, need, r, Sx.rank == 2 * r); fflush(stdout);
                if (got == need && r <= rmax) {
                    char fn[512]; snprintf(fn, sizeof fn, "%s_%ld.json", outp, restart); FILE *f = fopen(fn, "w");
                    fprintf(f, "{\"k\": %d, \"seed\": %llu, \"restart\": %ld, \"r\": %d, \"waste\": %d, \"planted\": %d, \"products\": [", kk, (unsigned long long)seed, restart, r, W, ms);
                    for (int i = 0; i < ms; i++) fprintf(f, "%s[%llu, %d, %d]", i ? ", " : "", (unsigned long long)P[i].z, P[i].a, P[i].b);
                    for (int j = 0; j < NCH; j++) fprintf(f, "%s[%llu, %d, %d]", (ms || j) ? ", " : "", (unsigned long long)POOL[CH[j]].z, POOL[CH[j]].a, POOL[CH[j]].b);
                    fprintf(f, "]}\n"); fclose(f);
                    printf("SOL %ld %d %s\n", restart, r, fn); fflush(stdout); nsol++; break;
                }
            }
        }
        restart++;
    }
    return 0;
}
