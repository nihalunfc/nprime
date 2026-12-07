import numpy as np, math, json
from .theory import density
LAM=1.57314; SQ=math.sqrt(12*LAM)
BINS=np.arange(0,4.0001,0.02); H_W=0.02
def Neff(T): return math.log(T/(2*math.pi))/SQ
def theta_s(t): return t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)
def unfold(t0,d):
    if t0<1e7: x=theta_s(t0+d)/np.pi
    else:
        th1=math.log(t0/(2*math.pi))/2
        t=t0+d; x=(0.5*t0*np.log1p(d/t0)+0.5*d*np.log(t/(2*np.pi))-0.5*d+1/(48*t))/np.pi
    return x
def binned_entropy_counts(c,n):
    P=c[c>0]/n; return -np.sum(P*np.log(P/H_W)) + (np.count_nonzero(c)-1)/(2*n)
def binned_entropy_density(p):
    # integrate density over bins finely
    fine=np.linspace(0,4,40001); v=p(fine); v=np.clip(v,0,None)
    P=np.array([np.trapezoid(v[i*200:(i+1)*200+1],fine[i*200:(i+1)*200+1]) for i in range(200)])
    P=P/P.sum(); P=P[P>0]; return -np.sum(P*np.log(P/H_W)), P
def H_of(s):
    c,_=np.histogram(s,BINS); return binned_entropy_counts(c,len(s))
def block_boot(s,f,nb=200,B=100,rng=np.random.default_rng(1)):
    n=len(s)//B; blocks=s[:n*B].reshape(n,B); v=[]
    for _ in range(nb):
        v.append(f(blocks[rng.integers(0,n,n)].ravel()))
    return float(np.std(v))
def ratio_mean(s):
    r=s[1:]/s[:-1]; return float(np.mean(np.minimum(r,1/r)))
def MI(s,bw=0.1):
    b=np.arange(0,4.0001,bw); c,_,_=np.histogram2d(s[:-1],s[1:],[b,b]); n=c.sum()
    P=c/n; px=P.sum(1); py=P.sum(0); m=P>0
    I=np.sum(P[m]*np.log(P[m]/(px[:,None]*py[None,:])[m]))
    # Miller-Madow style bias for MI: (Bxy - Bx - By +1)/(2n)
    I-= (np.count_nonzero(c)-np.count_nonzero(px)-np.count_nonzero(py)+1)/(2*n)
    return float(I)
