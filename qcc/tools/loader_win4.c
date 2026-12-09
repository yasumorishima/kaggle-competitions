/* own code (12-10): size-4 windows of loader_win.py with at least one L1 AND (index < nl1).
   A window D is rank deficient when some nonempty subset of its columns XORs to 0 on the rows not owned by D.
   usage: loader_win4 dump.bin */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); uint32_t h[3]; if (fread(h, 4, 3, f) != 3) return 1;
  int n = h[0], nl1 = h[1], W = h[2];
  uint64_t *col = malloc(8ull * W * n), *own = malloc(8ull * W * n);
  if (fread(col, 8, (size_t)W * n, f) != (size_t)W * n || fread(own, 8, (size_t)W * n, f) != (size_t)W * n) return 1;
  long hits = 0, tested = 0; int ex[8][4], ne = 0;
  for (int i = 0; i < nl1; i++) for (int j = i + 1; j < n; j++) for (int k = j + 1; k < n; k++) for (int l = k + 1; l < n; l++) {
    int d[4] = {i, j, k, l}; int def = 0; tested++;
    for (int s = 1; s < 16 && !def; s += 2) {   /* subsets that contain the L1 AND (bit 0); others are size-3 L2 windows */
      int z = 1;
      for (int w = 0; w < W && z; w++) {
        uint64_t m = ~(own[i*W+w] | own[j*W+w] | own[k*W+w] | own[l*W+w]), x = 0;
        for (int b = 0; b < 4; b++) if (s >> b & 1) x ^= col[d[b]*W+w];
        if (x & m) z = 0;
      }
      if (z) def = 1;
    }
    if (def) { hits++; if (ne < 8) { for (int b = 0; b < 4; b++) ex[ne][b] = d[b]; ne++; } }
  }
  printf("size-4 windows with an L1 AND: tested %ld, rank deficient %ld", tested, hits);
  for (int e = 0; e < ne; e++) printf(" (%d,%d,%d,%d)", ex[e][0], ex[e][1], ex[e][2], ex[e][3]);
  printf("\n"); return 0;
}
