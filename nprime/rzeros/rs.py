"""Riemann-Siegel zero finder for one window of zeros near index n0 (float64 + exact base phases)."""
import numpy as np, mpmath as mp, numba as nb, sys, time, math
TWO_PI=2*math.pi
def theta_mp(t): return mp.siegeltheta(t)
def t_of_index(n):
    # smooth count N(t) = theta(t)/pi + 1 ; zero n sits near N(t)=n-1/2
    mp.mp.dps=40
    return mp.findroot(lambda t: mp.siegeltheta(t)/mp.pi+1-(n-mp.mpf(1)/2), mp.mpf(2*mp.pi*n/mp.lambertw(n/mp.e)))
@nb.njit(fastmath=False,cache=True)
def C0(p):
    c=math.cos(TWO_PI*p)
    if abs(c)<1e-5:
        h=2e-5; return 0.5*(C0(p+h)+C0(p-h))
    return math.cos(TWO_PI*(p*p-p-1.0/16.0))/c
@nb.njit(parallel=False,cache=True)
def Zeval(d, th0, th1, t0, a, b, c):
    # d: offset from t0; theta(t0+d) via Taylor
    t=t0+d
    th=th0+0.5*t0*math.log1p(d/t0)+0.5*d*math.log(t/TWO_PI)-0.5*d+(1.0/(48*t)-1.0/(48*t0))
    x=math.sqrt(t/TWO_PI); m=int(x); p=x-m
    s=0.0
    for k in range(m):
        ph=th-a[k]-d*b[k]
        s+=c[k]*math.cos(ph)
    z=2*s
    sg=1.0 if (m-1)%2==0 else -1.0
    z+=sg*(t/TWO_PI)**-0.25*C0(p)
    return z
@nb.njit(parallel=True,cache=True)
def Zgrid(ds, th0, th1, t0, a, b, c):
    out=np.empty(ds.size)
    for i in nb.prange(ds.size):
        out[i]=Zeval(ds[i],th0,th1,t0,a,b,c)
    return out
@nb.njit(cache=True)
def refine(lo,hi,flo,fhi,th0,th1,t0,a,b,c):
    # Illinois
    side=0
    for it in range(60):
        r=(lo*fhi-hi*flo)/(fhi-flo)
        fr=Zeval(r,th0,th1,t0,a,b,c)
        if fr*fhi>0:
            hi=r; fhi=fr
            if side==-1: flo*=0.5
            side=-1
        else:
            lo=r; flo=fr
            if side==1: fhi*=0.5
            side=1
        if hi-lo<2e-9: break
    return 0.5*(lo+hi)
@nb.njit(parallel=True,cache=True)
def refine_all(L,H,FL,FH,th0,th1,t0,a,b,c):
    out=np.empty(L.size)
    for i in nb.prange(L.size):
        out[i]=refine(L[i],H[i],FL[i],FH[i],th0,th1,t0,a,b,c)
    return out
@nb.njit(cache=True)
def golden_min(lo,hi,sgn,th0,th1,t0,a,b,c):
    g=0.6180339887498949
    x1=hi-g*(hi-lo); x2=lo+g*(hi-lo)
    f1=sgn*Zeval(x1,th0,th1,t0,a,b,c); f2=sgn*Zeval(x2,th0,th1,t0,a,b,c)
    for it in range(50):
        if f1<f2:
            hi=x2; x2=x1; f2=f1; x1=hi-g*(hi-lo); f1=sgn*Zeval(x1,th0,th1,t0,a,b,c)
        else:
            lo=x1; x1=x2; f1=f2; x2=lo+g*(hi-lo); f2=sgn*Zeval(x2,th0,th1,t0,a,b,c)
        if f1<0 or f2<0: break
    if f1<f2: return x1,f1
    return x2,f2
def window(n0, K, sub=6):
    mp.mp.dps=40
    T0=t_of_index(n0); t0=float(T0)
    tend=t0+ (K+20)*TWO_PI/math.log(t0/TWO_PI)
    M=int(math.sqrt(tend/TWO_PI))+2
    tic=time.time()
    a=np.empty(M); b=np.empty(M); c=np.empty(M)
    T0mp=mp.mpf(t0)
    twopi=2*mp.pi
    for k in range(1,M+1):
        L=mp.log(k); v=T0mp*L
        a[k-1]=float(v-twopi*mp.floor(v/twopi)); b[k-1]=float(L); c[k-1]=k**-0.5
    th=mp.siegeltheta(T0mp); th0=float(th-twopi*mp.floor(th/twopi))
    th1=float(mp.log(T0mp/twopi)/2)
    tpre=time.time()-tic
    spacing=TWO_PI/math.log(t0/TWO_PI)
    W=tend-t0
    ds=np.arange(0,W,spacing/sub)
    Z=Zgrid(ds,th0,th1,t0,a,b,c)
    sc=np.nonzero(np.sign(Z[:-1])!=np.sign(Z[1:]))[0]
    zs=list(refine_all(ds[sc],ds[sc+1],Z[sc],Z[sc+1],th0,th1,t0,a,b,c))
    # dips: local min of |Z| without sign change
    absZ=np.abs(Z); extra=0
    idx=np.nonzero((absZ[1:-1]<absZ[:-2])&(absZ[1:-1]<absZ[2:])&(np.sign(Z[:-2])==np.sign(Z[2:]))&(np.sign(Z[1:-1])==np.sign(Z[2:])))[0]+1
    for i in idx:
        sg=np.sign(Z[i]); x,f=golden_min(ds[i-1],ds[i+1],sg,th0,th1,t0,a,b,c)
        if f<0:
            z1=refine(ds[i-1],x,Z[i-1],sg*f,th0,th1,t0,a,b,c)
            z2=refine(x,ds[i+1],sg*f,Z[i+1],th0,th1,t0,a,b,c)
            zs+= [z1,z2]; extra+=2
    zs=np.sort(np.array(zs))
    # Gram-style count check: N(t) smooth at end vs found count
    return t0, zs, dict(t0=t0,M=M,grid=len(ds),zeros=len(zs),extra=extra,pre_s=tpre,dips=len(idx),total_s=time.time()-tic)
if __name__=='__main__':
    n0=int(float(sys.argv[1])); K=int(float(sys.argv[2])); out=sys.argv[3]
    t0,zs,info=window(n0,K)
    np.savez_compressed(out,t0=t0,d=zs,n0=n0)
    print(info,flush=True)
