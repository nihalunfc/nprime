import math
N=2000
# j-744 via E4^3/Delta: compute integer series
def sigma3(n): return sum(d**3 for d in range(1,n+1) if n%d==0)
E4=[1]+[240*sigma3(n) for n in range(1,N+2)]
def mul(a,b,N):
    c=[0]*(N+1)
    for i,x in enumerate(a[:N+1]):
        if x:
            for j,y in enumerate(b[:N+1-i]): c[i+j]+=x*y
    return c
E43=mul(mul(E4,E4,N+1),E4,N+1)
# Delta/q = prod(1-q^k)^24 ; 1/(Delta/q) = prod (1-q^k)^-24 -> p24
p24=[0]*(N+2); p24[0]=1
# generic: coefficients of prod (1-q^k)^{-c} via sigma formula
def bos(c,N):
    a=[0]*(N+1); a[0]=1
    sig=[0]+[sum(d for d in range(1,n+1) if n%d==0) for n in range(1,N+1)]
    for n in range(1,N+1): a[n]=c*sum(sig[k]*a[n-k] for k in range(1,n+1))//n
    return a
b24=bos(24,N+1)
J=mul(E43,b24,N+1)  # = q*(j) ; J[n] = coeff of q^{n-1} in j
jc={n:J[n+1] for n in range(1,N)}  # c(n), coefficient of q^n in j (n>=1)
print(jc[1],jc[2])
def onset(a,c,eps,shift=True):
    S=lambda n: 2*math.pi*math.sqrt(c*(n-c/24)/6)
    last=None
    ok=[abs(math.log(a[n])-S(n))/math.log(a[n])<=eps for n in sorted(a)]
    ns=sorted(a)
    # first n after which all ok
    for i in range(len(ns)-1,-1,-1):
        if not ok[i]: return ns[i+1] if i+1<len(ns) else None
    return ns[0]
print("j 10%",onset(jc,24,.10),"5%",onset(jc,24,.05))
pb={n:b24[n] for n in range(2,N)}
print("bosons24 10%",onset(pb,24,.10))
p1=bos(1,N); print("p(n) 10%",onset({n:p1[n] for n in range(2,N)},1,.10))
def onset0(a,c,eps,shift):
    ns=sorted(a); S=lambda n: 2*math.pi*math.sqrt(c*(n+shift)/6)
    ok=[abs(math.log(a[n])-S(n))/math.log(a[n])<=eps for n in ns]
    for i in range(len(ns)-1,-1,-1):
        if not ok[i]: return ns[i+1]
    return ns[0]
print("j shift0 from n=1: 10%",onset0(jc,24,.10,0),"5%",onset0(jc,24,.05,0))
