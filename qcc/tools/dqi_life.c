// (own) Q-B step 1: register lifetime table of a DQI kmx circuit by classical lane simulation (no H; HMR = random bit + reset).
// A qubit is "live" while it is nonzero in at least one lane. Writes:
//   <out>.segs   : qubit open close          (live intervals, [open, close) in op index)
//   <out>.blocks : block_start max_occ min_occ T_lanes n_tof_ops   (per BS ops; T_lanes/L = expected Toffoli-like per shot)
// env SNAPFILE=<file of sorted op indices>: dump the qubit lane state (NQ x W u64) before each listed op to <out>.snap
// usage: dqi_life <kmx> qinit.bin binit.bin NQ NB W BS <out prefix>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define MW 64
int W, NQ, NB; uint64_t *Qv, *Bv; uint64_t stk[512][MW]; int sp = 0;
long op = 0; long *open_; char *nz; int occ = 0;
FILE *so; FILE *snf = NULL; long *snap = NULL; int nsnap = 0, si = 0;
static inline uint64_t *q(int i) { return Qv + (long)i * W; }
static inline uint64_t *b(int i) { return Bv + (long)i * W; }
static int isz(int i) { uint64_t *x = q(i); for (int w = 0; w < W; w++) if (x[w]) return 0; return 1; }
static void upd(int i) {   // after op `op` touched qubit i
  int z = isz(i);
  if (!z && !nz[i]) { nz[i] = 1; open_[i] = op; occ++; }
  else if (z && nz[i]) { nz[i] = 0; fprintf(so, "%d %ld %ld\n", i, open_[i], op + 1); occ--; }
}
static uint64_t rs = 88172645463325252ULL;
static inline uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
int main(int argc, char **argv) {
  if (argc < 9) { fprintf(stderr, "usage\n"); return 2; }
  FILE *f = fopen(argv[1], "r"); NQ = atoi(argv[4]); NB = atoi(argv[5]); W = atoi(argv[6]); long BS = atol(argv[7]);
  char fn[1024]; snprintf(fn, sizeof fn, "%s.segs", argv[8]); so = fopen(fn, "w");
  snprintf(fn, sizeof fn, "%s.blocks", argv[8]); FILE *bo = fopen(fn, "w");
  Qv = calloc((long)NQ * W, 8); Bv = calloc((long)NB * W, 8); open_ = calloc(NQ, sizeof(long)); nz = calloc(NQ, 1);
  FILE *g = fopen(argv[2], "rb"); if (fread(Qv, 8, (long)NQ * W, g) != (size_t)NQ * W) return 3; fclose(g);
  g = fopen(argv[3], "rb"); if (fread(Bv, 8, (long)NB * W, g) != (size_t)NB * W) return 3; fclose(g);
  for (int i = 0; i < NQ; i++) if (!isz(i)) { nz[i] = 1; open_[i] = 0; occ++; }
  { char *sp_ = getenv("SNAPFILE"); if (sp_) { FILE *sf = fopen(sp_, "r"); long v; snap = malloc(sizeof(long) * 200000);
      while (fscanf(sf, "%ld", &v) == 1) snap[nsnap++] = v; fclose(sf); snprintf(fn, sizeof fn, "%s.snap", argv[8]); snf = fopen(fn, "wb"); } }
  for (int w = 0; w < W; w++) stk[0][w] = ~0ULL;
  static char line[4096]; uint64_t m[MW];
  int bmax = occ, bmin = occ; long tl = 0, nt = 0, bstart = 0, ttot = 0;
  while (fgets(line, sizeof line, f)) {
    char a0[40], t[6][40]; int n = sscanf(line, "%39s %39s %39s %39s %39s %39s %39s", a0, t[0], t[1], t[2], t[3], t[4], t[5]);
    if (n <= 0) continue;
    if (!strcmp(a0, "APPEND_TO_REGISTER") || !strcmp(a0, "REGISTER")) continue;
    while (si < nsnap && snap[si] == op) { fwrite(&op, 8, 1, snf); fwrite(Qv, 8, (long)NQ * W, snf); si++; }
    memcpy(m, stk[sp], 8 * W);
    int na = n - 1;
    if (na >= 2 && !strcmp(t[na - 2], "if")) { uint64_t *c = b(atoi(t[na - 1] + 1)); for (int w = 0; w < W; w++) m[w] &= c[w]; na -= 2; }
    int a = na > 0 ? atoi(t[0] + 1) : 0, c2 = na > 1 ? atoi(t[1] + 1) : 0, c3 = na > 2 ? atoi(t[2] + 1) : 0;
    if (!strcmp(a0, "CX")) { uint64_t *x = q(c2), *y = q(a); for (int w = 0; w < W; w++) x[w] ^= y[w] & m[w]; upd(c2); }
    else if (!strcmp(a0, "CCX")) { uint64_t *x = q(c3), *y = q(a), *z = q(c2); long e = 0;
      for (int w = 0; w < W; w++) { x[w] ^= y[w] & z[w] & m[w]; e += __builtin_popcountll(m[w]); } tl += e; nt++; upd(c3); }
    else if (!strcmp(a0, "CCZ")) { long e = 0; for (int w = 0; w < W; w++) e += __builtin_popcountll(m[w]); tl += e; nt++; }
    else if (!strcmp(a0, "X")) { uint64_t *x = q(a); for (int w = 0; w < W; w++) x[w] ^= m[w]; upd(a); }
    else if (!strcmp(a0, "SWAP")) { uint64_t *x = q(a), *y = q(c2); for (int w = 0; w < W; w++) { uint64_t d = (x[w] ^ y[w]) & m[w]; x[w] ^= d; y[w] ^= d; } upd(a); upd(c2); }
    else if (!strcmp(a0, "HMR")) { uint64_t *x = q(a), *y = b(c2); for (int w = 0; w < W; w++) { uint64_t r = rnd(); y[w] = (y[w] & ~m[w]) | (r & m[w]); x[w] &= ~m[w]; } upd(a); }
    else if (!strcmp(a0, "R")) { uint64_t *x = q(a); for (int w = 0; w < W; w++) x[w] &= ~m[w]; upd(a); }
    else if (!strcmp(a0, "CZ") || !strcmp(a0, "Z") || !strcmp(a0, "NEG")) {}
    else if (!strcmp(a0, "BIT_INVERT")) { uint64_t *x = b(a); for (int w = 0; w < W; w++) x[w] ^= m[w]; }
    else if (!strcmp(a0, "BIT_STORE0")) { uint64_t *x = b(a); for (int w = 0; w < W; w++) x[w] &= ~m[w]; }
    else if (!strcmp(a0, "BIT_STORE1")) { uint64_t *x = b(a); for (int w = 0; w < W; w++) x[w] |= m[w]; }
    else if (!strcmp(a0, "PUSH_CONDITION")) { sp++; memcpy(stk[sp], m, 8 * W); }
    else if (!strcmp(a0, "POP_CONDITION")) { sp--; }
    else { fprintf(stderr, "unknown op %s at %ld\n", a0, op); return 1; }
    if (occ > bmax) bmax = occ; if (occ < bmin) bmin = occ;
    op++;
    if (op % BS == 0) { fprintf(bo, "%ld %d %d %ld %ld\n", bstart, bmax, bmin, tl, nt); ttot += tl; bstart = op; bmax = bmin = occ; tl = nt = 0; }
  }
  if (op > bstart) { fprintf(bo, "%ld %d %d %ld %ld\n", bstart, bmax, bmin, tl, nt); ttot += tl; }
  for (int i = 0; i < NQ; i++) if (nz[i]) fprintf(so, "%d %ld %ld\n", i, open_[i], op);
  fclose(so); fclose(bo); if (snf) fclose(snf);
  printf("ops %ld final_occ %d T_per_shot %.3f sp %d\n", op, occ, (double)ttot / (64.0 * W), sp);
  return 0;
}
