import numpy as np
rng=np.random.default_rng(1)
def goe_bulk(n):
    N=4*n; A=rng.normal(size=(N,N)); H=(A+A.T)/2; e=np.linalg.eigvalsh(H)/np.sqrt(N)
    # semicircle unfold radius sqrt(2)? use H with var: off-diag var 1/2 -> radius sqrt(2N)/sqrt(N)=sqrt2
    R=np.sqrt(2.0); x=np.clip(e/R,-1,1)
    Ncount=N*(0.5+(x*np.sqrt(1-x**2)+np.arcsin(x))/np.pi)
    s=np.sort(Ncount); m=len(s)//2; return s[m-n//2:m+n//2]
def rbar(x):
    s=np.diff(x); r=np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]); return r.mean()
def merge(x,d):
    out=[x[0]]
    for v in x[1:]:
        if v-out[-1]<d: out[-1]=(out[-1]+v)/2
        else: out.append(v)
    return np.array(out)
for d in (0,0.2,0.3,0.4):
    rs=[]
    for t in range(30):
        x=goe_bulk(600); x=x/np.diff(x).mean(); rs.append(rbar(merge(x,d)))
    print(d,np.mean(rs))
