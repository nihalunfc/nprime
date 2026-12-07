import math, mpmath as mp
from scipy.optimize import brentq
# Collatz Lundberg root
for th in (2.5,3.5):
    r=brentq(lambda r:0.5*th**(-r)+0.5*2**r-1,1e-6,5); print('theta',th,'r',r,'1-r',1-r)
# steps for 670617279 under T
n=670617279;s=0
while n!=1:
    n = n//2 if n%2==0 else (3*n+1)//2; s+=1
print('T steps',s)
print('2/ln(4/3)',2/math.log(4/3),' var', (0.5*math.log(3))**2/(0.5*math.log(4/3))**3)
# Lambda for BBLM
mp.mp.dps=20
g0=mp.euler; g1=mp.stieltjes(1)
S=mp.nsum(lambda k: 0, [1,1])
from sympy import primerange
s=sum(math.log(p)**2/(p-1)**2 for p in primerange(2,10**7))
# tail approx: sum_{p>X} log^2 p/p^2 ~ log X / X
X=1e7; s+= math.log(X)/X
L=g0**2+2*g1+s; print('Lambda',L)
print('Neff at 2.699e4', math.log(2.699e4/(2*math.pi))/math.sqrt(12*float(L)))
# Mersenne exponent counts
ex=[2,3,5,7,13,17,19,31,61,89,107,127,521,607,1279,2203,2281,3217,4253,4423,9689,9941,11213,19937,21701,23209,44497,86243,110503,132049,216091,756839,859433,1257787,1398269,2976221,3021377,6972593,13466917,20996011,24036583,25964951,30402457,32582657,37156667,42643801,43112609,57885161,74207281,77232917,82589933,136279841]
big=[p for p in ex if 500<=p<84267107]; print(len(ex),len(big), sum(p%4==1 for p in big), sum(p%8==1 for p in ex if p>=521), len([p for p in ex if p>=521]))
print('W0 143.2M-200M', math.exp(0.5772156649)*math.log2(200/143.2), 'P>=1',1-math.exp(-math.exp(0.5772156649)*math.log2(200/143.2)), 'to 1e9', math.exp(0.5772156649)*math.log2(1e9/143.2e6))
