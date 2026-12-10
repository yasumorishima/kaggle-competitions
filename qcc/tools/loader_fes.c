// own (12-10, #42): fast exhaustive search (Gray code) for a system of <=64 quadratic equations over GF(2) in n<=40 vars.
// stdin: n, then f0 (hex), then n lines d1_k = f(e_k)^f(0) (hex), then n*(n-1)/2 lines Q_jk (j<k, hex) = f(e_j+e_k)^f(e_j)^f(e_k)^f(0)
// stdout: SOL <x hex> for up to 16 solutions, then END
#include <stdio.h>
#include <stdint.h>
typedef unsigned long long u64;
static u64 Q[64][64], d1[64];
int main(){ int n; u64 f0; scanf("%d %llx",&n,&f0);
  u64 D[64]; for(int k=0;k<n;k++) scanf("%llx",&D[k]);
  for(int j=0;j<n;j++) for(int k=j+1;k<n;k++){ scanf("%llx",&Q[j][k]); Q[k][j]=Q[j][k]; }
  // derivative of f in direction k at x: D_k f(x) = f(x+e_k)+f(x) = D[k] + sum_j Q[k][j] x_j
  // FES: d1[k] holds D_k f at the point where bit k is next flipped (standard Bouillaguet et al. bookkeeping)
  for(int k=0;k<n;k++) d1[k]=D[k];
  for(int k=1;k<n;k++) d1[k]^=Q[k][k-1];   // initial correction: first time bit k flips, bit k-1 is set (gray of 2^k-1 ... )
  u64 y=f0; int ns=0; if(y==0){printf("SOL 0\n"); ns++;}
  u64 x=0; u64 N=1ULL<<n;
  for(u64 i=1;i<N;i++){ int k1=__builtin_ctzll(i); u64 r=i^(1ULL<<k1);
    if(r){ int k2=__builtin_ctzll(r); d1[k1]^=Q[k1][k2]; }
    y^=d1[k1]; x^=1ULL<<k1;
    if(y==0){ printf("SOL %llx\n",x); if(++ns>=16) break; } }
  printf("END\n"); return 0; }
