import numpy as np
def chi(zeta):
    ps=np.linspace(0,60,6001); Z=zeta(ps)
    hs=np.linspace(-0.5,1.5,4001)
    C=np.array([np.max(Z-ps*h) for h in hs])
    def m(q): return np.min((q*(hs-1)+C)/(1+hs))
    return -(m(4)-2*m(2))
SL=lambda p: p/9+2*(1-(2/3)**(p/3))
print('SL',chi(SL))
K62=lambda p,mu=0.2: p/3-mu*p*(p-3)/18
print('K62 mu .2',chi(K62))
