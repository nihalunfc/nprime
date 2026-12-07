import numpy as np
from numpy.polynomial import chebyshev as C
from numpy.polynomial.legendre import leggauss
SMAX=5.0
def E0(s,N=None,m=40):
    if s<=0: return 1.0
    x,w=leggauss(m); x=(x+1)*s/2; w=w*s/2
    d=x[:,None]-x[None,:]
    if N is None: K=np.sinc(d)
    else:
        with np.errstate(invalid='ignore',divide='ignore'):
            K=np.sin(np.pi*d)/(N*np.sin(np.pi*d/N))
        K[np.isnan(K)]=1.0
    A=np.sqrt(w)[:,None]*K*np.sqrt(w)[None,:]
    return np.linalg.det(np.eye(m)-A)
def density(N=None,deg=120):
    # Chebyshev fit of E(s) on [0,SMAX]; p = E''
    k=np.arange(deg+1); t=np.cos(np.pi*(k+0.5)/(deg+1)); s=(t+1)*SMAX/2
    e=np.array([E0(v,N) for v in s])
    c=C.chebfit(t,e,deg)
    c2=C.chebder(c,2)*(2/SMAX)**2
    return lambda ss: C.chebval(2*np.asarray(ss)/SMAX-1,c2)
def entropy(p,n=20001):
    s=np.linspace(0,SMAX,n); v=np.clip(p(s),1e-300,None)
    f=-v*np.log(v); f[v<1e-280]=0
    return np.trapezoid(f,s), np.trapezoid(v,s), np.trapezoid(s*v,s)
if __name__=='__main__':
    pinf=density(None); H,norm,mean=entropy(pinf); print('GUE H',H,'norm',norm,'mean',mean)
    for N in [3,4,5,6,8,10,15,20,40]:
        p=density(N); h,nn,mm=entropy(p); print(N,h,nn,mm,'N^2 dH',N*N*(h-H))
