from fractions import Fraction as F
def fk(k,p):
    v=F(0)
    for j in range(k-1,0,-1): v=F(j*j)/(p+v)
    return F(1,2)/(p+v)
def S(n): return sum(F((-1)**j,2*j+1) for j in range(n))
def L(m):
    v=F(0)
    for j in range(m-1,0,-1): v=F(j*j)/(2*j+1+v)
    return F(1)/(1+v)
Ls={L(m):m for m in range(1,90)}
for j in range(1,6):
    a=S(j)+(-1)**j*fk(j,2*j); b=S(j+1)+(-1)**(j+1)*fk(j,2*j+2)
    print(j, Ls.get(a), Ls.get(b))
print(all(L(2*j)==S(j)+(-1)**j*fk(j,2*j) and L(2*j+1)==S(j+1)+(-1)**(j+1)*fk(j,2*j+2) for j in range(1,41)))
