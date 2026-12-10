// own code (12-10, kaggle-notes #42 restart): linear matroid parity over GF(2) for loader_wsynth.py
// (generic skew matrix Y = sum x_i (a_i b_i^T + b_i a_i^T) over GF(2^16), rank Y = 2 nu) + self-reduction.
// stdin: d N seed / N lines "a_hex b_hex" (d-bit vectors, hex little-endian words as printed by python)
// stdout: "NU nu" then "SET i1 i2 ..." (a maximum set of lines with independent union)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef uint16_t g;
static g EXP[1<<17], LOG[1<<16];
static void ginit(){ uint32_t x=1; for(int i=0;i<65535;i++){EXP[i]=x; LOG[x]=i; x<<=1; if(x&0x10000) x^=0x1100B;} for(int i=65535;i<131072;i++) EXP[i]=EXP[i-65535]; }
static inline g gmul(g a,g b){ if(!a||!b) return 0; return EXP[LOG[a]+LOG[b]]; }
static inline g ginv(g a){ return EXP[65535-LOG[a]]; }
static int d,N; static uint8_t *A,*B; static g *X; static g *Y,*Wk;
static uint64_t rs=88172645463325252ULL; static uint64_t rnd(){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
static void addterm(int i, g x){ // Y += x (a b^T + b a^T)
  uint8_t *a=A+(size_t)i*d,*b=B+(size_t)i*d;
  for(int r=0;r<d;r++){ if(!a[r]&&!b[r]) continue;
    for(int c=0;c<d;c++){ g v=0; if(a[r]&&b[c]) v^=x; if(b[r]&&a[c]) v^=x; Y[r*d+c]^=v; } }
}
static int rankY(){ memcpy(Wk,Y,sizeof(g)*d*d); int r=0;
  for(int c=0;c<d&&r<d;c++){ int p=-1; for(int i=r;i<d;i++) if(Wk[i*d+c]){p=i;break;} if(p<0) continue;
    if(p!=r) for(int j=0;j<d;j++){ g t=Wk[p*d+j]; Wk[p*d+j]=Wk[r*d+j]; Wk[r*d+j]=t; }
    g iv=ginv(Wk[r*d+c]); int lp=LOG[iv];
    for(int j=c;j<d;j++) if(Wk[r*d+j]) Wk[r*d+j]=EXP[LOG[Wk[r*d+j]]+lp];
    for(int i=r+1;i<d;i++){ g f=Wk[i*d+c]; if(!f) continue; int lf=LOG[f]; g *ri=Wk+i*d, *rr=Wk+r*d;
      for(int j=c;j<d;j++) if(rr[j]) ri[j]^=EXP[LOG[rr[j]]+lf]; }
    r++; }
  return r; }
static void readhex(char *s, uint8_t *v){ int L=strlen(s); for(int k=0;k<d;k++){ int pos=L-1-k/4; if(pos<0){v[k]=0;continue;} char ch=s[pos]; int h=(ch>='0'&&ch<='9')?ch-'0':(ch|32)-'a'+10; v[k]=(h>>(k%4))&1; } }
int main(int argc,char**argv){ ginit(); unsigned long seed; if(scanf("%d %d %lu",&d,&N,&seed)!=3) return 1; rs^=seed*0x9E3779B97F4A7C15ULL; rnd();
  A=calloc((size_t)N*d,1); B=calloc((size_t)N*d,1); X=calloc(N,sizeof(g)); Y=calloc((size_t)d*d,sizeof(g)); Wk=calloc((size_t)d*d,sizeof(g));
  char sa[256],sb[256]; for(int i=0;i<N;i++){ if(scanf("%255s %255s",sa,sb)!=2) return 2; readhex(sa,A+(size_t)i*d); readhex(sb,B+(size_t)i*d); }
  for(int i=0;i<N;i++){ do X[i]=rnd()&0xFFFF; while(!X[i]); addterm(i,X[i]); }
  int R=rankY(); printf("NU %d\n",R/2); fflush(stdout);
  if(argc>1 && atoi(argv[1])==0) return 0;
  int *ord=malloc(N*sizeof(int)); for(int i=0;i<N;i++) ord[i]=i;
  for(int i=N-1;i>0;i--){ int j=rnd()%(i+1); int t=ord[i]; ord[i]=ord[j]; ord[j]=t; }
  char *keep=calloc(N,1); int kept=0;
  for(int t=0;t<N;t++){ int i=ord[t]; addterm(i,X[i]); int r=rankY(); if(r<R){ addterm(i,X[i]); keep[i]=1; kept++; } }
  printf("SET"); for(int i=0;i<N;i++) if(keep[i]) printf(" %d",i); printf("\n"); return 0; }
