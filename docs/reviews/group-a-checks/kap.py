from math import gcd
def step(dv,B,n):
    k=n//2; x=sum(dv[i]*(B**(n-1-i)-B**i) for i in range(k))
    dg=[]
    for _ in range(n): dg.append(x%B); x//=B
    dg.sort(reverse=True)
    return tuple(dg[i]-dg[n-1-i] for i in range(k))
def cycles(B,n):
    import itertools
    k=n//2
    states=[v for v in itertools.combinations_with_replacement(range(B-1,-1,-1),k)]
    cyc=set()
    for s in states:
        seen={}
        x=s
        while x not in seen: seen[x]=1; x=step(x,B,n)
        c=[x]; y=step(x,B,n)
        while y!=x: c.append(y); y=step(y,B,n)
        if any(c[0]): cyc.add(min(c)+(len(c),)) if False else cyc.add((min(c),len(c)))
    return sorted(l for _,l in cyc)
def lam(d):
    m=1;x=2%d
    while x!=1 and x!=d-1: x=x*2%d; m+=1
    return m
from sympy import divisors, totient
bad=[]
for B in range(3,200):
    m=B+1
    while m%2==0: m//=2
    pred=sorted(sum(([lam(d)]*(int(totient(d))//(2*lam(d))) for d in divisors(m) if d>1),[]))
    if cycles(B,2)!=pred: bad.append(B)
print("two-digit mismatches",bad)
def ebd(B):
    e=0;u=B
    while u%2==0: u//=2;e+=1
    if u>=5:
        r=list(cycles(u,4))
        if (2**e-1)%u==0: r.append(e+1)
        if u==5 and e%4==2: r.append(2*(e+1))
    elif u==3: r=[3*(e+1)] if e%2 else [e+1,2*(e+1)]
    else:
        r=[e,e+2]*((e-1)//2) if e%2 else [e//2,e//2+1]+[e,e+2]*((e-2)//2)
    return sorted(r)
print("even-base mismatches",[B for B in range(4,130,2) if cycles(B,4)!=ebd(B)])
print("5-digit unique:",[B for B in range(3,80) if len(cycles(B,5))==1])
print("7-digit unique:",[B for B in range(3,40) if len(cycles(B,7))==1])
print(6214403/11078936, (6214403-0.5609337204*11078936)/(0.5609337204*0.4390662796*11078936)**.5)
