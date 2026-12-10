// own code (12-10, kaggle-notes #42): rank-1 target search for the L1 bank decoder of a type-B loader.
// Find u, v in V = span(w_1..w_m) (bank functions, <=192 banks as 3 x u64) with u&v in T (phi_k(u&v) = 0 for c <= 64
// functionals) and u&v not in V. Gray-code walk over u (coefficients); the c x m matrix M(u)[k][l] = phi_k(u & w_l) needs a
// kernel beyond the trivial one (v = 1 and v = u), then v in that kernel. ~0.6 us per u on one core (12-10).
// stdin: m c ntrials seed, then m lines of 3 hex words (w), then c lines of 3 hex words (phi).
// stdout: "FOUND <u-coef hex 2 words> <v-coef hex 2 words>" (coefficient bitmasks over w, m <= 128) or "NONE".
#include <stdio.h>
#include <stdint.h>
#include <string.h>
typedef unsigned long long u64;
static u64 W[128][3], PHI[64][3], E[128][3]; static int EP[128], ne=0;
static u64 rs; static u64 rnd(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
static int par(const u64*a,const u64*b){ return __builtin_parityll((a[0]&b[0])^(a[1]&b[1])^(a[2]&b[2])); }
static int top(const u64*a){ for(int i=2;i>=0;i--) if(a[i]) return 64*i+63-__builtin_clzll(a[i]); return -1; }
static int inV(u64*x){ u64 y[3]={x[0],x[1],x[2]}; for(;;){ int t=top(y); if(t<0) return 1; int j; for(j=0;j<ne;j++) if(EP[j]==t) break;
  if(j==ne) return 0; for(int i=0;i<3;i++) y[i]^=E[j][i]; } }
int main(void){
  int m,c; long long nt; u64 seed; if(scanf("%d %d %lld %llu",&m,&c,&nt,&seed)!=4) return 1; rs=seed*2654435761ULL+88172645463325252ULL;
  for(int i=0;i<m;i++) for(int j=0;j<3;j++) scanf("%llx",&W[i][j]);
  for(int i=0;i<c;i++) for(int j=0;j<3;j++) scanf("%llx",&PHI[i][j]);
  // echelon of V
  for(int i=0;i<m;i++){ u64 y[3]={W[i][0],W[i][1],W[i][2]}; for(;;){ int t=top(y); if(t<0) break; int j; for(j=0;j<ne;j++) if(EP[j]==t) break;
      if(j==ne){ memcpy(E[ne],y,sizeof y); EP[ne++]=t; break; } for(int k=0;k<3;k++) y[k]^=E[j][k]; } }
  // T[i][l] = c-bit word, bit k = phi_k(w_i & w_l); columns of M(u) = XOR_{i in u} T[i][l]; Gray-code walk over u
  static u64 T[128][128];
  for(int i=0;i<m;i++) for(int l=0;l<m;l++){ u64 y[3]={W[i][0]&W[l][0],W[i][1]&W[l][1],W[i][2]&W[l][2]}; u64 t=0;
      for(int k=0;k<c;k++) t|=(u64)par(y,PHI[k])<<k; T[i][l]=t; }
  u64 uc[2]={rnd(),rnd()}; if(m<64) {uc[0]&=(1ULL<<m)-1; uc[1]=0;} else if(m<128) uc[1]&=(1ULL<<(m-64))-1;
  u64 C[128]; for(int l=0;l<m;l++){ C[l]=0; for(int i=0;i<m;i++) if((uc[i>>6]>>(i&63))&1) C[l]^=T[i][l]; }
  int perm[128]; for(int i=0;i<m;i++) perm[i]=i; for(int i=m-1;i>0;i--){ int j=rnd()%(i+1); int t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
  for(long long tr=1;tr<=nt;tr++){
    int fb=perm[__builtin_ctzll((u64)tr)%m]; uc[fb>>6]^=1ULL<<(fb&63); for(int l=0;l<m;l++) C[l]^=T[fb][l];
    { // fast rank test: pivot table indexed by leading bit
      u64 piv[64]; u64 have=0; int dep=0;
      // column 0 is the constant (u & 1 = u in V: always a zero column) and v = u is always in the kernel,
      // so a useful kernel needs two dependencies among columns 1..m-1
      for(int l=1;l<m && dep<2;l++){ u64 cl=C[l];
        while(cl){ int p=63-__builtin_clzll(cl); if(!((have>>p)&1)){ piv[p]=cl; have|=1ULL<<p; break; } cl^=piv[p]; }
        if(!cl) dep++; }
      if(dep<2) continue; }
    u64 col[128], comb[128][2]; int pv[128]; int np=0;
    for(int l=1;l<m;l++){ u64 cl=C[l]; u64 cb[2]={0,0}; cb[l>>6]|=1ULL<<(l&63);
      for(int j=0;j<np;j++) if((cl>>pv[j])&1){ cl^=col[j]; cb[0]^=comb[j][0]; cb[1]^=comb[j][1]; }
      if(cl){ int p=63-__builtin_clzll(cl);
        for(int j=0;j<np;j++) if((col[j]>>p)&1){ col[j]^=cl; comb[j][0]^=cb[0]; comb[j][1]^=cb[1]; }
        col[np]=cl; comb[np][0]=cb[0]; comb[np][1]=cb[1]; pv[np]=p; np++; }
      else {
        u64 u[3]={0,0,0}, v[3]={0,0,0};
        for(int i=0;i<m;i++){ if((uc[i>>6]>>(i&63))&1) for(int k=0;k<3;k++) u[k]^=W[i][k]; if((cb[i>>6]>>(i&63))&1) for(int k=0;k<3;k++) v[k]^=W[i][k]; }
        u64 g[3]={u[0]&v[0],u[1]&v[1],u[2]&v[2]}; if(!inV(g)){ printf("FOUND %llx %llx %llx %llx %lld\n",uc[0],uc[1],cb[0],cb[1],tr); return 0; } }
    }
  }
  printf("NONE\n"); return 0; }
