from math import isqrt
def chak(d):
    s=isqrt(d); a0=s if d-s*s < (s+1)**2-d else s+1
    a,b,k=a0,1,a0*a0-d; mp=a0; out=[(a,b,k)]
    while k!=1:
        K=abs(k); r=(-mp)%K
        # candidates m>0 in class r near sqrt d
        m1=s-((s-r)%K); m2=m1+K
        cands=[m for m in (m1,m2) if m>0]
        m=min(cands,key=lambda m:(abs(m*m-d),-m))
        a,b,k=(a*m+d*b)//K,(a+b*m)//K,(m*m-d)//k; mp=m
        out.append((a,b,k))
    return out
import math
cnt=0;ex=[]
for d in range(2,20000):
    if isqrt(d)**2==d: continue
    c=chak(d)
    for kk in (-1,2,-2):
        n=sum(1 for t in c if t[2]==kk)
        if n>1: ex.append((d,kk,n))
    n4=[i for i,t in enumerate(c) if abs(t[2])==4 and t[0]%2]
    if len(n4)>1: cnt+=1; 
    if len(n4)>1 and len(ex)<3: ex.append((d,'4odd',n4,len(c)))
print("multi -1/±2:",[e for e in ex if e[1]!='4odd'][:5])
print("cycles with >1 odd ±4:",cnt, [e for e in ex if e[1]=='4odd'][:3])
c=chak(61); print(len(c),[t[2] for t in c])
# check 4odd positions vs log eps fraction
import mpmath as mp
mp.mp.dps=50
fr=set()
for d in range(5,20000,8):
    if isqrt(d)**2==d: continue
    c=chak(d); a,b,_=c[-1]; le=mp.log(a+b*mp.sqrt(d))
    for t in c:
        if abs(t[2])==4 and t[0]%2:
            fr.add(round(float(mp.log((t[0]+t[1]*mp.sqrt(d))/2)/le)*6,3))
print(sorted(fr)[:20])

def rcf(d):
    s=isqrt(d); m,q,a=0,1,s; qs=[]
    while True:
        m=q*a-m; q=(d-m*m)//q; a=(s+m)//q; qs.append(a)
        if a==2*s: break
    return qs if len(qs)%2==0 else qs+qs
def S(qs):
    tot=0;run=0
    for x in qs:
        if x==1: run+=1
        else: tot+=(run+1)//2; run=0
    return tot
bad=0;sc=sr=0
for d in range(2,100000):
    if isqrt(d)**2==d: continue
    q=rcf(d); C=len(chak(d)); R=len(q)
    if C!=R-S(q): bad+=1
    sc+=C; sr+=R
print("identity failures",bad,"pooled",sc/sr, math.log((1+5**.5)/2,2))
from sympy import isprime
badp=0
for p in range(11,200000):
    if not isprime(p) or p%8==5: continue
    c=chak(p); B=next(i for i,t in enumerate(c) if t[2] in (-1,2,-2,4,-4))
    if B!=(len(c)-2)//2 or len(c)%2: badp+=1
print("middle-law failures",badp)
