exec(open('chak.py').read().split('import math')[0])
from math import isqrt
def rcf_full(d):
    s=isqrt(d); m,q,a=0,1,s; qs=[s]
    while True:
        m=q*a-m; q=(d-m*m)//q; a=(s+m)//q; qs.append(a)
        if a==2*s: break
    per=qs[1:]
    if len(per)%2: per=per+per
    return [s]+per
bad=0;tested=0
for d in range(2,30000):
    if isqrt(d)**2==d: continue
    a=rcf_full(d); R=len(a)-1
    if a[R//2]==1: continue
    tested+=1
    # convergents
    p0,q0,p1,q1=1,0,a[0],1; conv=[(1,0),(a[0],1)]
    for x in a[1:R]:
        p0,q0,p1,q1=p1,q1,x*p1+p0,x*q1+q0; conv.append((p1,q1))
    g=conv[1+R//2-1]  # gamma_{R/2-1}
    c=chak(d); C=len(c)
    if C%2 or (c[(C-2)//2][0],c[(C-2)//2][1])!=g: bad+=1
print(tested,bad)
