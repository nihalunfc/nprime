import mpmath as mp
mp.mp.dps=40
def DN(k,p):
    D=[mp.mpf(1),mp.mpf(p)]; N=[mp.mpf(0),mp.mpf(1)/2]
    for j in range(1,k): D.append(p*D[j]+j*j*D[j-1]); N.append(p*N[j]+j*j*N[j-1])
    return D[k],N[k]
R=lambda p:(mp.digamma(mp.mpf(p+3)/4)-mp.digamma(mp.mpf(p+1)/4))/4
I=lambda k,p: mp.quad(lambda x: x**p*((1-x*x)/(1+x*x))**k/(1+x*x),[0,1])
e=lambda k,p: DN(k,p)[0]*R(p)-DN(k,p)[1]
for k,p in [(0,3.3),(1,2.5),(3,4.0),(5,7.2)]:
    print('LemI',k,p, mp.nstr(e(k,p)-(-1)**k*mp.factorial(k)*I(k,p),5))
for k,p in [(0,3.0),(2,5.5),(4,8.0)]:
    print('shiftD',mp.nstr(2*DN(k+1,p)[0]-(p+2*k+1)*DN(k,p)[0]-(p-1)*DN(k,p-2)[0],5),
          'shiftE',mp.nstr(2*e(k+1,p)-(p+2*k+1)*e(k,p)+(p-1)*e(k,p-2),5))
for n in (1,2,5):
    D=lambda k,m: DN(k,2*m)[0]
    print('Dlink',mp.nstr((2*n+1)*D(n,n+1)-(4*n+1)*D(n,n)-2*n*n*D(n-1,n),5),
          'Leg',mp.nstr(D(n,n)-mp.factorial(n)*(-1)**n*mp.legendre(2*n,1j),5),mp.nstr(D(n,n+1)-mp.factorial(n)*(1j)**(-2*n-1)*mp.legendre(2*n+1,1j),5))
