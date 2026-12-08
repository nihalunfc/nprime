"""g - A(g) over all even g in [200,2400], vectorised; fit c1 ln g + c0 (paper: 1.004 ln g + 2.38).
Also a 3-term fit k2/g = a ln g + b + c g^-1/2 through exact k2 at g=600 (this check), 1000, 1550, 2400 (JSON)."""
import sys, math, numpy as np
sys.path.insert(0, __file__.rsplit('/',1)[0])
from singular_series_k2k3 import tailconst, small
def A(g):
    a=np.arange(2,g,2); lr=np.zeros(a.size); ok=np.ones(a.size,bool)
    for p in small:
        if p>g: break
        if p==2: continue
        ng=1 if g%p==0 else 2
        ra=a%p; nu=ng+((ra!=0)&(ra!=g%p))
        ok&=nu<p
        lr+=np.log1p(-np.minimum(nu,p-0.5)/p)-math.log1p(-1/p)-math.log1p(-ng/p)
    # p=2: nu=1 for all -> factor (1-1/2)(1-1/2)^-3 / ((1-1/2)(1-1/2)^-2) = 2
    return float((np.exp(lr+math.log(2)+tailconst(3,g))*ok).sum())
gs=np.arange(200,2401,2); r=np.array([g-A(g) for g in gs])
c=np.polyfit(np.log(gs),r,1); res=r-np.polyval(c,np.log(gs))
print("all even g in [200,2400]: g-A = %.4f ln g + %.3f ; rms resid %.3f, max %.3f"%(c[0],c[1],res.std(),abs(res).max()))
print("check A(100) =",A(100),"(pairs script: 92.354703)")
G=np.array([600,1000,1550,2400.]); K=np.array([-2303.432,-4113.140019670536,-6742.00696641556,-10988.822991594207])/G
X=np.vstack([np.log(G),np.ones(4),G**-0.5]).T; co=np.linalg.lstsq(X,K,rcond=None)[0]
print("k2/g = %.3f ln g + %.3f + %.2f g^-1/2"%tuple(co))
