from fractions import Fraction as F
import mpmath as mp
def fk(k,p):  # J-fraction convergent, exact
    v=F(0)
    for j in range(k-1,0,-1): v=F(j*j)/(p+v)
    return F(1,2)/(p+v)
def S(n): return sum(F((-1)**j,2*j+1) for j in range(n))
# Lagrange CF for arctan(1): 1/(1+1/(3+4/(5+9/(7+...))))
def L(m):
    v=F(0)
    for j in range(m-1,0,-1): v=F(j*j)/(2*j+1+v)
    return F(1)/(1+v)
# L(m) here has m partial denominators 1,3,...,2m-1, so the paper's L_m (denominators up to 2m+1) is L(m+1)
ok=all(L(2*j)==S(j)+(-1)**j*fk(j,2*j) and L(2*j+1)==S(j+1)+(-1)**(j+1)*fk(j,2*j+2) for j in range(1,40))
print("staircase j<40",ok)
# Prop series constant numerator k<=8
import sympy as sp
p=sp.symbols('p')
for k in range(1,9):
    v=0
    for j in range(k-1,0,-1): v=sp.Integer(j*j)/(p+v)
    f=sp.Rational(1,2)/(p+v); f=sp.cancel(f)
    m=sp.symbols('m')
    e=sp.factor(sp.cancel(1/m - f.subs(p,m-1)-f.subs(p,m+1)))
    Dk=sp.denom(f); lc=sp.Poly(Dk,p).LC(); Dk=sp.expand(Dk*2/lc)
    target=(-1)**k*4*sp.factorial(k)**2/(m*Dk.subs(p,m-1)*Dk.subs(p,m+1))
    print(k, sp.simplify(e-target)==0)
mp.mp.dps=60
Lp=mp.diff(lambda s: mp.dirichlet(s,[0,1,0,-1]),1); Lv=mp.pi/4
print("V=",mp.log(4/mp.pi)-mp.euler+2*Lp/Lv)
# diagonal ratio n=160
mp.mp.dps=400
def R(pp): return (mp.digamma(mp.mpf(pp+3)/4)-mp.digamma(mp.mpf(pp+1)/4))/4
def fkm(k,pp):
    v=mp.mpf(0)
    for j in range(k-1,0,-1): v=j*j/(pp+v)
    return mp.mpf(1)/2/(pp+v)
for n in (10,160):
    E=(-1)**n*(R(2*n)-fkm(n,2*n)); print(n, E/(mp.pi*(mp.sqrt(2)-1)**(4*n+1)))
# rate lam=1.5 between k=200,400 (cheaper)
def Phi(l): return 2*mp.asinh(l/2)+l*mp.asinh(2/l)
mp.mp.dps=1500
for lam in (1.5,4):
    e1=abs(R(lam*200)-fkm(200,lam*200)); e2=abs(R(lam*400)-fkm(400,lam*400))
    print(lam, -(mp.log(e2)-mp.log(e1))/200, Phi(lam))
