import numpy as np, math
from scipy.integrate import quad
N=20_000_000
s=np.ones(N+1,bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
a=s[1::2].astype(float)  # a[k]=1 if 2k+1 prime
a[0]=0  # 1 not prime
L=1<<int(np.ceil(np.log2(2*len(a))))
f=np.fft.rfft(a,L); c=np.rint(np.fft.irfft(f*f,L)[:len(a)*2]).astype(np.int64)
# c[m] = ordered pairs of odd primes with sum 2(m+1)
def G(two_n):
    m=two_n//2-1; o=c[m]; d=1 if (two_n//2)%2==1 and s[two_n//2] else 0
    return (o+d)//2
print(G(100),G(1000),G(10**6))
# window
x0=7_000_000; K=411116
tn=np.arange(x0,x0+2*K,2)
Gv=np.array([ (c[t//2-1] + (1 if (t//2)%2 and s[t//2] else 0))//2 for t in tn])
C2=0.6601618158468696
def sing(n):
    r=1.0;m=n
    while m%2==0: m//=2
    p=3
    while p*p<=m:
        if m%p==0:
            r*=(p-1)/(p-2)
            while m%p==0: m//=p
        p+=2
    if m>1: r*=(m-1)/(m-2)
    return r
S=np.array([sing(t//2) for t in tn])
xs=np.linspace(tn[0],tn[-1],50)
I=np.array([quad(lambda t:1/(math.log(t)*math.log(X-t)),2,X-2,limit=400,points=[10,100,1000,X/2])[0] for X in xs])
HL=C2*S*np.interp(tn,xs,I)
r=Gv/HL; print('mean ratio',r.mean())
p=np.polyfit(tn,r,1); mu=np.polyval(p,tn)*HL; z=(Gv-mu)/np.sqrt(mu)
F=np.mean([b.var() for b in np.array_split(z,8)]); print('F',F)
# neighbour correlations vs Sigma2
def S2(h): 
    r=C2; m=h
    while m%2==0: m//=2
    for p in range(3,m+1,2):
        if m%p==0 and all(p%q for q in range(3,int(p**.5)+1,2)): r*=(p-1)/(p-2)
    return r
rho=[np.corrcoef(z[:-h],z[h:])[0,1] for h in range(1,61)]
sig=[S2(h)-1 for h in range(1,61)]
print('r(rho,S2-1)',np.corrcoef(rho,sig)[0,1], 'mean S2 over h<=60', np.mean([S2(h) for h in range(1,61)]))
