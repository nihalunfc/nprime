from math import gcd, isqrt
V=10**13
vals={}
def lcm(a,b): return a//gcd(a,b)*b
n=0
while (n+1)*(n+2)*(n+3)//2<=V*2:
    v=lcm(n+1,n+2); k=2
    while True:
        v=lcm(v,n+k+1); k+=1
        if v>V: break
        vals.setdefault(v,[]).append((n,k))
    n+=1
sol=[]
for v,L in vals.items():
    # k=2 partner: m(m+1)... lcm(m+1,m+2)=(m+1)(m+2)=v
    r=isqrt(4*v+1)
    if r*r==4*v+1:
        a=(r-1)//2  # a(a+1)=v -> block {a,a+1} => m=a-1
        L2=L+[(a-1,2)]
    else: L2=L
    if len(L2)>1:
        for i in range(len(L2)):
            for j in range(len(L2)):
                (n1,k1),(n2,k2)=L2[i],L2[j]
                if n2>=n1+k1: sol.append((v,L2[i],L2[j]))
print(sorted(sol))
# block radicals k=3..5 up to 2e5
def rad_set(x):
    s=set();p=2
    while p*p<=x:
        while x%p==0: s.add(p); x//=p
        p+=1
    if x>1: s.add(x)
    return frozenset(s)
M=60000
R=[None]+[rad_set(i) for i in range(1,M+10)]
for k in (3,4,5,6):
    d={}
    for n in range(0,M):
        key=frozenset().union(*[R[n+i] for i in range(1,k+1)])
        d.setdefault(key,[]).append(n)
    pairs=[(a+1,b+1) for v in d.values() for a in v for b in v if b>=a+k]
    print(k,len(pairs),sorted(pairs)[-3:])
