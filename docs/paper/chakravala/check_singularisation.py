import math,sys
from multiprocessing import Pool
def chak(d):
    s=math.isqrt(d); a=s if d-s*s<=(s+1)**2-d else s+1
    b,k,mp=1,a*a-d,a; out=[(1,0),(a,b)]
    while k!=1:
        K=abs(k); r=(-mp)%K; m1=s-((s-r)%K); m2=m1+K
        m=m2 if m1<=0 else (m1 if d-m1*m1<m2*m2-d else m2)
        a,b=(a*m+d*b)//K,(a+b*m)//K; k=(m*m-d)//k; mp=m; out.append((a,b))
    return out
def check(d):
    s=math.isqrt(d)
    if s*s==d: return 0
    P,Q,a=0,1,s; q=[]
    while True:
        P=a*Q-P; Q=(d-P*P)//Q; a=(s+P)//Q; q.append(a)
        if Q==1: break
    l=len(q); R=l if l%2==0 else 2*l; A=[s]+(q*(1 if l%2==0 else 2))  # a_0..a_R
    conv=[(1,0)]; h0,h1,k0,k1=1,s,0,1; conv.append((h1,k1))
    for x in A[1:R]:
        h0,h1=h1,x*h1+h0; k0,k1=k1,x*k1+k0; conv.append((h1,k1))
    # conv[i] = convergent index i-1, i=0..R
    ch=chak(d); cs=set(ch)
    if not cs<=set(conv): return 1
    skipped=[i-1 for i,c in enumerate(conv) if c not in cs]   # convergent indices n
    for n in skipped:
        if A[n+1]!=1: return 2
    # per run counts
    i=1; 
    while i<=R:
        if A[i]==1:
            j=i
            while j<=R and A[j]==1: j+=1
            m=j-i; cnt=sum(1 for n in skipped if i<=n+1<j)
            if cnt!=(m+1)//2: return 3
            i=j
        else: i+=1
    if ch!=[c for c in conv if c in cs]: return 4
    return 0
if __name__=="__main__":
    N=int(sys.argv[1])
    with Pool(4) as p: r=p.map(check,range(2,N),chunksize=500)
    from collections import Counter; print(Counter(r))
