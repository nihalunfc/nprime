import numpy as np, math
N=20000
isp=np.ones(N+1,bool); isp[:2]=False
for i in range(2,int(N**.5)+1):
    if isp[i]: isp[i*i::i]=False
def first_err(s,seed):
    rng=np.random.default_rng(seed); cov=np.zeros(N+2,bool)
    for n in range(2,N+1):
        if cov[n]:
            if isp[n]: return n
            continue
        if not isp[n]: return n
        k=N//n
        if k<2: continue
        t=n+np.cumsum(n*(1+s*rng.standard_normal(k)))
        t=np.rint(t[t<N+.5]).astype(int); t=t[(t>n)&(t<=N)]; cov[t]=True
    return None
sig=[1e-3,3e-3,1e-2,3e-2]
allf=[]
for s in sig:
    f=[first_err(s,sd) for sd in range(30)]
    f=[x if x else N for x in f]
    allf.append(f)
    print(s, "seed7:",first_err(s,7),"median",int(np.median(f)),"IQR",np.percentile(f,[25,75]).astype(int),"min",min(f),"max",max(f))
med=np.array([np.median(f) for f in allf])
b,a=np.polyfit(np.log(sig),np.log(med),1); print("fit on medians: c=%.2f slope=%.3f"%(math.exp(a),b))
# bootstrap slope using random single seeds
rng=np.random.default_rng(0); sl=[]
for _ in range(2000):
    y=[f[rng.integers(30)] for f in allf]; sl.append(np.polyfit(np.log(sig),np.log(y),1)[0])
print("single-seed slope 95%:",np.percentile(sl,[2.5,50,97.5]))
