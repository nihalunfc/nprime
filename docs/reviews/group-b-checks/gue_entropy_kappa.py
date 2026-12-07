import numpy as np
x0,w0=np.polynomial.legendre.leggauss(50)
def E(s,N=None):
    x=(x0+1)*s/2; w=w0*s/2
    d=x[:,None]-x[None,:]
    if N is None: K=np.sinc(d)
    else:
        with np.errstate(invalid='ignore',divide='ignore'):
            K=np.sin(np.pi*d)/(N*np.sin(np.pi*d/N))
        K[np.isnan(K)]=1.0
    sw=np.sqrt(w)
    return np.linalg.det(np.eye(len(x))-sw[:,None]*K*sw[None,:])
def p(s,N=None,h=2e-3):
    return (E(s+h,N)-2*E(s,N)+E(s-h,N))/h**2
s=np.linspace(0.004,5.5,2200)
def H(N=None):
    pv=np.array([p(t,N) for t in s]); pv=np.clip(pv,1e-300,None)
    f=-pv*np.log(pv); 
    return np.trapezoid(f,s), np.trapezoid(pv,s), pv
HG,norm,pG=H(); print('HG',HG,'norm',norm)
for N in (40,80):
    HN,nN,pN=H(N); print(N,'kappa est',N**2*(HG-HN), 'int r2 logp', np.trapezoid(N**2*(pN-pG)*np.log(np.clip(pG,1e-300,None)),s))
