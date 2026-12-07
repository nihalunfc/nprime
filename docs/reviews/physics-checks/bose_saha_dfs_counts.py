import numpy as np, bisect, sys
from sympy import primerange
def run(x,k,lim):
    P=list(primerange(2,lim+1)); 
    # DFS over nondecreasing prime sequences; last prime counted with bisect
    N=0; s3=0
    def dfs(prod,start_idx,remaining,n3):
        nonlocal N,s3
        if remaining==1:
            lo=P[start_idx]; hi=x//prod
            if hi<lo: return
            j=bisect.bisect_right(P,hi)
            cnt=j-start_idx
            if cnt<=0: return
            N+=cnt
            s3+=cnt*n3 + (1 if (start_idx<=1<j) else 0)
            return
        i=start_idx
        while i<len(P):
            p=P[i]
            if prod*p**remaining>x: break
            dfs(prod*p,i,remaining-1,n3+(p==3)); i+=1
    dfs(1,0,k,0)
    return N,s3/N
lim=lambda x,k: x//2**(k-1)+1
for x,k in [(10**9,19),(2*10**9,20),(10**9,20),(2*10**9,21)]:
    print(x,k,run(x,k,lim(x,k)))
for k in (21,22,23,24,25,26):
    x=10**10; print('1e10',k,run(x,k,lim(x,k)))
