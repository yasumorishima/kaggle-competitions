// DQI lane simulation (copy of dqi_lanes.c) that also flags class 4: CCX that exactly uncomputes an AND (target == a&b before), i.e. a measurement-based-uncompute candidate. 12-08: 0 of 312,246 on 3fb3bafb (1,024 lanes).
// usage: dqi_lanes <kmx> qinit.bin binit.bin <W words> <segments out> <flagged CCX out>; inputs from dqi_lane_init.py
// classical lane simulation of a DQI kmx (no H). Per qubit, record segments: a segment opens at a touch when the
// qubit was all-zero (over all lanes) before it, and closes at the last touch after which it is all-zero.
// usage: lanes kmx qinit.bin binit.bin W segs.txt
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define NQ 900
#define NB 691866
#define MW 1024
int W; uint64_t *Q,*B; uint64_t stk[256][MW]; int sp=0;
long nconst=0,nzero=0,nlin=0,nccx=0,nexec=0; long open_[NQ], lastz[NQ]; int isopen[NQ]; int inreg[NQ];
FILE*so; FILE*fl; long nseg=0; long op=0;
static inline uint64_t* q(int i){return Q+(long)i*W;}
static inline uint64_t* b(int i){return B+(long)i*W;}
static int zero(int i){uint64_t*x=q(i);for(int w=0;w<W;w++) if(x[w]) return 0; return 1;}
static void pre(int i){ if(!isopen[i]){ isopen[i]=1; open_[i]=op; } }
static void post(int i){ if(zero(i)){ fprintf(so,"%d %ld %ld\n",i,open_[i],op); nseg++; isopen[i]=0; } }
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); W=atoi(argv[4]); so=fopen(argv[5],"w"); fl=fopen(argv[6],"w");
  Q=calloc((long)NQ*W,8); B=calloc((long)NB*W,8);
  FILE*g=fopen(argv[2],"rb"); fread(Q,8,(long)NQ*W,g); fclose(g);
  g=fopen(argv[3],"rb"); fread(B,8,(long)NB*W,g); fclose(g);
  for(int w=0;w<W;w++) stk[0][w]=~0ULL;
  static char line[4096]; uint64_t m[MW];
  // register qubits: open from time 0
  long ln=0;
  while(fgets(line,sizeof line,f)){
    char a0[32]; char t1[32]="",t2[32]="",t3[32]="",t4[32]="",t5[32]="";
    int nt=sscanf(line,"%31s %31s %31s %31s %31s %31s",a0,t1,t2,t3,t4,t5);
    if(!strcmp(a0,"APPEND_TO_REGISTER")){ int i=atoi(t1+1); if(t1[0]=='q'){inreg[i]=1;isopen[i]=1;open_[i]=0;} continue;}
    if(!strcmp(a0,"REGISTER")) continue;
    memcpy(m,stk[sp],8*W);
    // condition "if bX" at the end
    char*toks[6]={a0,t1,t2,t3,t4,t5}; int n=nt;
    if(n>=3 && !strcmp(toks[n-2],"if")){ uint64_t*c=b(atoi(toks[n-1]+1)); for(int w=0;w<W;w++) m[w]&=c[w]; n-=2; }
    if(!strcmp(a0,"BIT_INVERT")){uint64_t*x=b(atoi(t1+1)); for(int w=0;w<W;w++) x[w]^=m[w];}
    else if(!strcmp(a0,"CX")){int c=atoi(t1+1),t=atoi(t2+1); pre(t); pre(c); uint64_t*x=q(t),*y=q(c); for(int w=0;w<W;w++) x[w]^=y[w]&m[w]; post(t); post(c);}
    else if(!strcmp(a0,"BIT_STORE0")){uint64_t*x=b(atoi(t1+1)); for(int w=0;w<W;w++) x[w]&=~m[w];}
    else if(!strcmp(a0,"BIT_STORE1")){uint64_t*x=b(atoi(t1+1)); for(int w=0;w<W;w++) x[w]|=m[w];}
    else if(!strcmp(a0,"PUSH_CONDITION")){ sp++; memcpy(stk[sp],m,8*W); }
    else if(!strcmp(a0,"POP_CONDITION")){ sp--; }
    else if(!strcmp(a0,"CZ")){int c=atoi(t1+1),t=atoi(t2+1); pre(c);pre(t);post(c);post(t);}
    else if(!strcmp(a0,"Z")){int c=atoi(t1+1); pre(c);post(c);}
    else if(!strcmp(a0,"CCZ")){int a=atoi(t1+1),c=atoi(t2+1),t=atoi(t3+1); pre(a);pre(c);pre(t);post(a);post(c);post(t);}
    else if(!strcmp(a0,"NEG")){}
    else if(!strcmp(a0,"SWAP")){int u=atoi(t1+1),v=atoi(t2+1); pre(u);pre(v); uint64_t*x=q(u),*y=q(v); for(int w=0;w<W;w++){uint64_t d=(x[w]^y[w])&m[w]; x[w]^=d;y[w]^=d;} post(u);post(v);}
    else if(!strcmp(a0,"CCX")){int a=atoi(t1+1),c=atoi(t2+1),t=atoi(t3+1); pre(a);pre(c);pre(t); uint64_t*x=q(t),*y=q(a),*z=q(c); nccx++; int any=0,ya1=1,ya0=1,za1=1,za0=1,pz=1,pa=1,pb=1,ue=1,tz=1;
      for(int w=0;w<W;w++){ if(m[w]) any=1; uint64_t mm=m[w]; if((y[w]&mm)!=mm) ya1=0; if(y[w]&mm) ya0=0; if((z[w]&mm)!=mm) za1=0; if(z[w]&mm) za0=0;
        uint64_t p=y[w]&z[w]&mm; if(p) pz=0; if(p!=(y[w]&mm)) pa=0; if(p!=(z[w]&mm)) pb=0; if((x[w]^p)&mm) ue=0; if(x[w]&mm) tz=0; }
      if(any){ nexec++; int cls=0; if(ya1||ya0||za1||za0){nconst++;cls=1+ (ya1?1:0)*0;} else if(pz){nzero++;cls=2;} else if(pa||pb){nlin++;cls=3;}
        if(ue && !cls) cls=4;
        if(cls){ long ne=0; for(int w=0;w<W;w++) ne+=__builtin_popcountll(m[w]); fprintf(fl,"%ld %d %ld %d%d%d%d%d%d\n",op,cls,ne,ya1,ya0,za1,za0,pa,pb);} }
      for(int w=0;w<W;w++) x[w]^=y[w]&z[w]&m[w]; post(a);post(c);post(t);}
    else if(!strcmp(a0,"X")){int t=atoi(t1+1); pre(t); uint64_t*x=q(t); for(int w=0;w<W;w++) x[w]^=m[w]; post(t);}
    else if(!strcmp(a0,"HMR")){int t=atoi(t1+1); pre(t); uint64_t*x=q(t),*y=b(atoi(t2+1)); for(int w=0;w<W;w++){ uint64_t r=((uint64_t)rand()<<33)^((uint64_t)rand()<<11)^rand(); y[w]=(y[w]&~m[w])|(r&m[w]); x[w]&=~m[w];} post(t);}
    else if(!strcmp(a0,"R")){int t=atoi(t1+1); pre(t); uint64_t*x=q(t); for(int w=0;w<W;w++) x[w]&=~m[w]; post(t);}
    else { fprintf(stderr,"unknown op %s at %ld\n",a0,op); return 1; }
    op++;
  }
  for(int i=0;i<NQ;i++) if(isopen[i]) {fprintf(so,"%d %ld %ld\n",i,open_[i],op); nseg++;}
  fclose(so); fclose(fl); printf("ops %ld segs %ld ccx %ld exec %ld constctl %ld andzero %ld andlin %ld\n",op,nseg,nccx,nexec,nconst,nzero,nlin);
}
