import numpy as np, sys
def run(a,nu,N,tmax=6.0,Wstop=1e4):
    x=-np.pi+2*np.pi*np.arange(N)/N; k=np.fft.rfftfreq(N,1/N); kc=k<=N/3
    sgn=-1j*np.sign(k)  # Hilbert: H(cos)=sin
    w=np.fft.rfft(-np.sin(x))
    def rhs(wh):
        wh=wh*kc; om=np.fft.irfft(wh,N); Hw=np.fft.irfft(sgn*wh,N)
        uh=np.zeros_like(wh); uh[1:]=sgn[1:]*wh[1:]/(1j*k[1:]); u=np.fft.irfft(uh,N)
        wx=np.fft.irfft(1j*k*wh,N)
        return np.fft.rfft(om*Hw - a*u*wx)
    t=0; Wp=0
    L=-nu*k**2
    while t<tmax:
        om=np.fft.irfft(w,N); W=np.abs(om).max(); Wp=max(Wp,W)
        if W>Wstop: return 'blowup',t,Wp
        uh=np.zeros_like(w); uh[1:]=sgn[1:]*w[1:]/(1j*k[1:]); umax=np.abs(np.fft.irfft(uh,N)).max()
        dt=min(0.05/W, 0.4*(2*np.pi/N)/(abs(a)*umax+1e-12), tmax-t)
        E=np.exp(L*dt/2); E2=E*E
        k1=rhs(w); k2=rhs(E*(w+dt/2*k1)); k3=rhs(E*w+dt/2*k2); k4=rhs(E2*w+dt*E*k3)
        w=E2*w+dt/6*(E2*k1+2*E*(k2+k3)+k4); t+=dt
    return 'stopped',t,Wp
for a,nu,N in [(0,1e-3,16384),(0,1e-2,16384),(-0.1,3e-3,8192),(-0.5,1e-2,8192),(0.25,1e-2,16384)]:
    print(a,nu,N,run(a,nu,N),flush=True)
