import numpy as np, math
from collections import deque
def formula(n,k,s,m):
    d=0
    while True:
        B=s*(1+k*((k-1)**d-1)/(k-2))
        if n*math.exp(-B/n)<m: return d
        d+=1
def rgraph(n,k,rng):
    adj=[set() for _ in range(n)]
    for _ in range(k//2):
        p=rng.permutation(n)
        for i in range(n):
            if p[i]!=i: adj[i].add(p[i]); adj[p[i]].add(i)
    return adj
def dmin(adj,S,m):
    n=len(adj); dist=[-1]*n; q=deque()
    for s in S: dist[s]=0; q.append(s)
    while q:
        u=q.popleft()
        for v in adj[u]:
            if dist[v]<0: dist[v]=dist[u]+1; q.append(v)
    d=sorted(dist,reverse=True)  # far first; ties by index don't change m-th distance
    return d[m-1]
rng=np.random.default_rng(1)
for n in (512,2048,8192):
  for k in (4,6,10,16):
    res=[]
    for t in range(5):
        adj=rgraph(n,k,rng); S=rng.choice(n,64,replace=False)
        res.append(dmin(adj,S,64))
    print(n,k,formula(n,k,64,64),res)
