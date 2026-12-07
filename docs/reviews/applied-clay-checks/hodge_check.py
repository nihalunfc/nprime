import numpy as np, itertools, math, sys
def count(m, n):  # n even, number of entries n+2
    k=n//2; units=[t for t in range(1,m) if math.gcd(t,m)==1]
    L=n+2
    # enumerate tuples a_0..a_{L-2} free, last determined
    vals=np.arange(1,m)
    grids=np.array(np.meshgrid(*([vals]*(L-1)),indexing='ij')).reshape(L-1,-1)
    last=(-grids.sum(0))%m
    ok=last!=0
    A=np.vstack([grids[:,ok], last[ok]])
    good=np.ones(A.shape[1],bool)
    for t in units:
        s=((t*A)%m).sum(0)
        good&= s==(k+1)*m
    A=A[:,good]
    # pair-decomposable?
    def pairdec(col):
        c=list(col)
        def rec(c):
            if not c: return True
            a=c[0]
            for i in range(1,len(c)):
                if (a+c[i])%m==0 and rec(c[1:i]+c[i+1:]): return True
            return False
        return rec(c)
    npair=sum(1 for j in range(A.shape[1]) if not pairdec(A[:,j]))
    return A.shape[1], npair
for m in map(int, sys.argv[1:]):
    tot,np_=count(m,4); print(m, "hodge chars", tot, "non-pair", np_, "144(m-5)=",144*(m-5) if m%5==0 else 0)
