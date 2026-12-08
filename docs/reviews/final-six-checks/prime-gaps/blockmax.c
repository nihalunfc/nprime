/* Independent segmented sieve (odd-only, byte per odd).  Usage: blockmax H nblocks [blk=1e8] [first_block=0]
   Prints, per 1e8 block of [H, H + nblocks*blk): block index, #primes in block, largest gap starting in block, its start. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
typedef unsigned long long u64; typedef unsigned __int128 u128;
static u64 isqrt64(u64 n){u64 r=(u64)sqrtl((long double)n);while(r*r>n)r--;while((r+1)*(r+1)<=n)r++;return r;}
int main(int c,char**v){
  u64 H=strtoull(v[1],0,10); long nb=atol(v[2]); u64 blk=c>3?strtoull(v[3],0,10):100000000ULL; long b0=c>4?atol(v[4]):0;
  u64 PAD=20000; u64 top=H+(b0+nb)*blk+PAD; u64 R=isqrt64(top)+1;
  char*s=calloc(R+1,1); u64 np=0; for(u64 i=2;i<=R;i++) if(!s[i]){np++; for(u64 j=i*i;j<=R;j+=i) s[j]=1;}
  uint32_t*P=malloc(np*4); np=0; for(u64 i=3;i<=R;i++) if(!s[i]) P[np++]=(uint32_t)i; free(s);
  u64 len=blk+PAD; unsigned char*buf=malloc(len/2);
  for(long b=b0;b<b0+nb;b++){
    u64 lo=H+b*blk; /* lo even; buf[i] <-> lo+2i+1 */
    memset(buf,1,len/2);
    for(u64 k=0;k<np;k++){u64 p=P[k]; if((u128)p*p>=lo+len) break;
      u64 st; if(p*p>=lo) st=p*p; else {u64 r=lo%p; st=r?lo+p-r:lo;} if(st%2==0) st+=p;
      for(u64 j=(st-lo)/2;j<len/2;j+=p) buf[j]=0;}
    u64 cnt=0,best=0,where=0; long last=-1;
    for(u64 i=0;i<len/2;i++) if(buf[i]){ if(last>=0 && (u64)last<blk/2){u64 g=2*(i-last); if(g>best){best=g;where=lo+2*last+1;}}
        if(i<blk/2) cnt++; else if(last>=0 && (u64)last<blk/2){last=i;break;} last=i; if(i>=blk/2) break;}
    printf("%ld %llu %llu %llu\n",b,cnt,best,where); fflush(stdout);
  }
  return 0;}
