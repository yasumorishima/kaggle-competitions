// #36: scan a DQI kmx for conditional CCZ (and CCX) that can share one gate with the condition XORed.
// Two CCZ whose control forms span the same 3-dim subspace (GF(2) linear forms of history atoms, constants
// modded out) apply the same cubic phase up to CZ/Z (Clifford) terms, so CCZ^c1 ... CCZ^c2 == CCZ^(c1^c2) at the
// later place plus free corrections. Two CCX that XOR the same AND (same 2-dim control span) into the same target,
// with the target not read in between, likewise merge. Execution masks come from a classical lane simulation
// (inputs from dqi_lane_init.py), so the saving per shot is sum(pop m_i) - pop(xor m_i) over lanes.
// Also counts CCX whose AND (mod span<a,b>) is already held exactly by another qubit (CX would do).
// usage: dqi_ccz_share <kmx> qinit.bin binit.bin <W> <ccz.bin> <ccx.bin>
// records: ccz.bin = {i64 op, i64 line, i32 rank, i32 depth, u64 key[3], u64 mask[W]}
//          ccx.bin = {i64 op, i64 group, i32 rank, i32 cond, u64 key[2], u64 mask[W]}  (group: chain id, -1 = none)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define NQ 900
#define NB 700000
#define MW 64
#define MAXD 256
int W; uint64_t *Q,*B; uint64_t stk[MAXD][MW]; int sp=0;
uint64_t h[NQ];
// symbolic frames
int fdepth=0; long fid[MAXD]; uint64_t fold[MAXD][NQ]; unsigned char fseen[MAXD][NQ]; int flist[MAXD][NQ]; int fn[MAXD];
static uint64_t rs=0x9E3779B97F4A7C15ULL;
static uint64_t mix(uint64_t x){x^=x>>31;x*=0xBF58476D1CE4E5B9ULL;x^=x>>29;x*=0x94D049BB133111EBULL;x^=x>>32;return x;}
static uint64_t fresh(void){rs+=0x9E3779B97F4A7C15ULL;return mix(rs)|1;}
static int msb(uint64_t x){return 63-__builtin_clzll(x);}
static int rref(uint64_t*v,int n){int r=0;for(int i=0;i<n;i++){int j=i;for(int k=i+1;k<n;k++) if(v[k]>v[j]) j=k; uint64_t t=v[i];v[i]=v[j];v[j]=t;
  if(!v[i]) break; int p=msb(v[i]); for(int k=0;k<n;k++) if(k!=i && (v[k]>>p&1)) v[k]^=v[i]; r++;} return r;}
static void setq(int q,uint64_t v){ if(fdepth){int d=fdepth-1; if(!fseen[d][q]){fseen[d][q]=1;fold[d][q]=h[q];flist[d][fn[d]++]=q;}} h[q]=v; }
static void fpush(long id){int d=fdepth++; fid[d]=id; for(int i=0;i<fn[d];i++) fseen[d][flist[d][i]]=0; fn[d]=0;}
static void fpop(void){int d=--fdepth; for(int i=0;i<fn[d];i++){int q=flist[d][i]; uint64_t old=fold[d][q],nw=h[q],v;
    fseen[d][q]=0; if(nw==old) v=old; else v=old^mix((uint64_t)fid[d]*0x2545F4914F6CDD1DULL^mix(nw^old));
    if(fdepth){int e=fdepth-1; if(!fseen[e][q]){fseen[e][q]=1;fold[e][q]=old;flist[e][fn[e]++]=q;}} h[q]=v;} fn[d]=0;}
// AND of two linear forms, exact up to hashing: ab = uv + a1b1 u + a2b2 v with (u,v) the rref basis of span<a,b>
static uint64_t andval(uint64_t a,uint64_t b,uint64_t*key,int*rk){uint64_t v[2]={a,b}; int r=rref(v,2); key[0]=v[0];key[1]=v[1];*rk=r;
  if(r<2) return 0; // degenerate (linear or constant): caller treats as fresh
  // express a,b in (u,v): coefficient of u = bit at msb(u)
  int pu=msb(v[0]),pv=msb(v[1]); int a1=a>>pu&1,a2=a>>pv&1,b1=b>>pu&1,b2=b>>pv&1;
  return mix(v[0]*0x9E3779B97F4A7C15ULL^mix(v[1]))^(a1&b1?v[0]:0)^(a2&b2?v[1]:0);}
// CCX merge chains: per target qubit, last CCX (if target unread since)
long pend_op[NQ], pend_grp[NQ]; uint64_t pend_key[NQ][2]; long ngrp=0;
static void rd(int q){pend_op[q]=-1;}
static inline uint64_t* qq(int i){return Q+(long)i*W;}
static inline uint64_t* bb(int i){return B+(long)i*W;}
static int pint(const char*s){return atoi(s+1);}
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); W=atoi(argv[4]); FILE*oz=fopen(argv[5],"wb"),*ox=fopen(argv[6],"wb");
  Q=calloc((long)NQ*W,8); B=calloc((long)NB*W,8);
  FILE*g=fopen(argv[2],"rb"); if(fread(Q,8,(long)NQ*W,g)!=(size_t)NQ*W){fprintf(stderr,"qinit\n");return 1;} fclose(g);
  g=fopen(argv[3],"rb"); long nbr=fread(B,8,(long)NB*W,g); fclose(g); fprintf(stderr,"bits read %ld\n",nbr/W);
  for(int w=0;w<W;w++) stk[0][w]=~0ULL;
  for(int i=0;i<NQ;i++){h[i]=0;pend_op[i]=-1;}
  char*line=NULL; size_t cap=0; long ln=0,op=0,nccz=0,nccx=0,ndeg=0,nreuse=0,reuse_exec=0; uint64_t m[MW];
  while(getline(&line,&cap,f)>0){ ln++;
    char*tk[8]; int n=0; char*s=line; while(n<8){ while(*s==' ') s++; if(!*s||*s=='\n') break; tk[n++]=s; while(*s&&*s!=' '&&*s!='\n') s++; if(*s){*s=0;s++;} }
    if(!n) continue; char*a0=tk[0];
    if(a0[0]=='A'){ int i=pint(tk[1]); if(tk[1][0]=='q') h[i]=fresh(); continue; }
    if(!strcmp(a0,"REGISTER")) continue;
    memcpy(m,stk[sp],8*W); int cond=0;
    if(n>=3 && !strcmp(tk[n-2],"if")){ uint64_t*c=bb(pint(tk[n-1])); for(int w=0;w<W;w++) m[w]&=c[w]; n-=2; cond=1; }
    if(!strcmp(a0,"PUSH_CONDITION")){ sp++; memcpy(stk[sp],m,8*W); fpush(op); op++; continue; }
    if(!strcmp(a0,"POP_CONDITION")){ sp--; fpop(); op++; continue; }
    if(a0[0]=='B'){ uint64_t*x=bb(pint(tk[1]));
      if(!strcmp(a0,"BIT_INVERT")) for(int w=0;w<W;w++) x[w]^=m[w];
      else if(!strcmp(a0,"BIT_STORE0")) for(int w=0;w<W;w++) x[w]&=~m[w];
      else if(!strcmp(a0,"BIT_STORE1")) for(int w=0;w<W;w++) x[w]|=m[w];
      else {fprintf(stderr,"unknown %s\n",a0);return 1;} op++; continue; }
    if(!strcmp(a0,"NEG")){op++;continue;}
    if(cond) fpush(op);
    if(!strcmp(a0,"CX")){int c=pint(tk[1]),t=pint(tk[2]); uint64_t*x=qq(t),*y=qq(c); for(int w=0;w<W;w++) x[w]^=y[w]&m[w]; rd(c); setq(t,h[t]^h[c]);}
    else if(!strcmp(a0,"SWAP")){int u=pint(tk[1]),v=pint(tk[2]); uint64_t*x=qq(u),*y=qq(v); for(int w=0;w<W;w++){uint64_t d=(x[w]^y[w])&m[w]; x[w]^=d;y[w]^=d;}
      uint64_t a=h[u],b=h[v]; setq(u,b); setq(v,a);
      if(cond){rd(u);rd(v);} else {long t1=pend_op[u],t2=pend_grp[u]; uint64_t k0=pend_key[u][0],k1=pend_key[u][1];
        pend_op[u]=pend_op[v];pend_grp[u]=pend_grp[v];pend_key[u][0]=pend_key[v][0];pend_key[u][1]=pend_key[v][1];
        pend_op[v]=t1;pend_grp[v]=t2;pend_key[v][0]=k0;pend_key[v][1]=k1;}}
    else if(!strcmp(a0,"X")){int t=pint(tk[1]); uint64_t*x=qq(t); for(int w=0;w<W;w++) x[w]^=m[w];}
    else if(!strcmp(a0,"Z")){rd(pint(tk[1]));}
    else if(!strcmp(a0,"CZ")){rd(pint(tk[1]));rd(pint(tk[2]));}
    else if(!strcmp(a0,"CCZ")){int a=pint(tk[1]),b=pint(tk[2]),c=pint(tk[3]); rd(a);rd(b);rd(c);
      uint64_t v[3]={h[a],h[b],h[c]}; int r=rref(v,3); int64_t rec[2]={op,ln}; int32_t ri[2]={r,sp+cond};
      fwrite(rec,8,2,oz); fwrite(ri,4,2,oz); fwrite(v,8,3,oz); fwrite(m,8,W,oz); nccz++;}
    else if(!strcmp(a0,"CCX")){int a=pint(tk[1]),b=pint(tk[2]),t=pint(tk[3]); uint64_t*x=qq(t),*y=qq(a),*z=qq(b);
      for(int w=0;w<W;w++) x[w]^=y[w]&z[w]&m[w]; rd(a);rd(b);
      uint64_t key[2]; int r; uint64_t av=andval(h[a],h[b],key,&r); if(r<2){av=fresh();ndeg++;}
      if(r==2){ uint64_t c4[4]={av,av^key[0],av^key[1],av^key[0]^key[1]}; int hit=-1;
        for(int qx=0;qx<NQ&&hit<0;qx++){ if(qx==t) continue; for(int j=0;j<4;j++) if(h[qx]==c4[j]){hit=qx;break;} }
        if(hit>=0){ long ne=0; for(int w=0;w<W;w++) ne+=__builtin_popcountll(m[w]); nreuse++; reuse_exec+=ne; } }
      long grp=-1; if(r==2 && pend_op[t]>=0 && pend_key[t][0]==key[0] && pend_key[t][1]==key[1]) grp=pend_grp[t];
      if(r==2){ if(grp<0) grp=ngrp++; pend_op[t]=op; pend_grp[t]=grp; pend_key[t][0]=key[0]; pend_key[t][1]=key[1]; } else rd(t);
      int64_t rec[2]={op,grp}; int32_t ri[2]={r,sp+cond}; fwrite(rec,8,2,ox); fwrite(ri,4,2,ox); fwrite(key,8,2,ox); fwrite(m,8,W,ox); nccx++;
      setq(t,h[t]^av);}
    else if(!strcmp(a0,"HMR")){int t=pint(tk[1]); uint64_t*x=qq(t),*y=bb(pint(tk[2])); for(int w=0;w<W;w++){ uint64_t r=fresh(); y[w]=(y[w]&~m[w])|(r&m[w]); x[w]&=~m[w];} rd(t); setq(t,0);}
    else if(!strcmp(a0,"R")){int t=pint(tk[1]); uint64_t*x=qq(t); for(int w=0;w<W;w++) x[w]&=~m[w]; rd(t); setq(t,0);}
    else if(!strcmp(a0,"S")||!strcmp(a0,"T")||!strcmp(a0,"S_DAG")||!strcmp(a0,"T_DAG")){rd(pint(tk[1]));}
    else { fprintf(stderr,"unknown op %s at line %ld\n",a0,ln); return 1; }
    if(cond) fpop();
    op++;
    if((ln&0xFFFFFF)==0) fprintf(stderr,"line %ld\n",ln);
  }
  fclose(oz); fclose(ox); printf("lines %ld ccz %ld ccx %ld ccx_degenerate %ld ccx_chains %ld ccx_and_already_held %ld (exec lanes %ld)\n",ln,nccz,nccx,ndeg,ngrp,nreuse,reuse_exec);
  return 0;
}
