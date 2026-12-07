import numpy as np, numba as nb
S=10**8
@nb.njit(cache=True)
def spf_sieve(n):
    spf=np.zeros(n+1,np.int32)
    for i in range(2,n+1):
        if spf[i]==0:
            for j in range(i,n+1,i):
                if spf[j]==0: spf[j]=i
    return spf
@nb.njit(cache=True)
def run(spf,S):
    out=[]
    for s in range(3,S+1,2):
        m=s; sig=1
        while m>1:
            p=spf[m]; e=0
            while m%p==0: m//=p; e+=1
            # (p^(2e+1)-1)/(p-1)
            t=1; pw=1
            for k in range(2*e): pw*=p; t+=pw
            sig*=t
        n=s*s; d=2*n-sig
        if d!=0 and sig% (d if d>0 else -d)==0:
            x=sig//d
            if x>=2 or x<=-2: out.append((s,x))
    return out
spf=spf_sieve(S)
print(run(spf,S))
