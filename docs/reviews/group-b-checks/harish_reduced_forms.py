import numpy as np, numba as nb, math
@nb.njit(cache=True)
def ct(t):
    D=t*t-4; sD=math.sqrt(D); tot=0.0
    for b in range(t%2 if t%2 else 2, int(sD)+1, 2):
        if b<=0 or b*b>=D: continue
        N=(D-b*b)//4
        q=1
        while q*q<=N:
            if N%q==0:
                for a in (q, N//q):
                    if a==q and q*q==N and a!=q: pass
                    if sD-b < 2*a < sD+b:
                        tot+=2*math.log((b+sD)/(2*a))  # a>0 and a<0 (c sign flips): two forms
                if q*q==N:
                    # counted a=q twice above
                    a=q
                    if sD-b < 2*a < sD+b: tot-=2*math.log((b+sD)/(2*a))
            q+=1
    return 2*tot
print('c(3)',ct(3), math.log((7+3*math.sqrt(5))/2))
T=1000
c=np.array([0.0,0,0]+[ct(t) for t in range(3,T+1)])
lam2=lambda t:((t+math.sqrt(t*t-4))/2)**2
psi=np.cumsum(c)
E=[]
for t in range(300,1000):
    x=lam2(t); ps=psi[t]-c[t]/2  # midpoint
    E.append((ps-x)/math.sqrt(x))
print('mean E [300,1000)',np.mean(E), 'sd',np.std(E))
E=[]
for t in range(100,300):
    x=lam2(t); ps=psi[t]-c[t]/2; E.append((ps-x)/math.sqrt(x))
print('mean E [100,300)',np.mean(E),'sd',np.std(E))
