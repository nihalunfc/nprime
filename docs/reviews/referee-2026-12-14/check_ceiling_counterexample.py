import json,sys,numpy as np
from scipy.linalg import expm
d=json.load(open(sys.argv[1]));W=np.array(d['rates']);C=np.array(d['currents']);T=d['T']
n=len(W);Kmax=40;nk=2*Kmax+1
# generator on (state,k)
N=n*nk;L=np.zeros((N,N))
idx=lambda i,k:i*nk+(k+Kmax)
for i in range(n):
  for j in range(n):
    if i!=j and W[i,j]>0:
      for k in range(-Kmax,Kmax+1):
        k2=k+C[i,j]
        if -Kmax<=k2<=Kmax: L[idx(j,k2),idx(i,k)]+=W[i,j]
        L[idx(i,k),idx(i,k)]-=W[i,j]
# steady state of W
G=W.T-np.diag(W.sum(1));w,v=np.linalg.eig(G);pi=np.real(v[:,np.argmin(abs(w))]);pi/=pi.sum()
db=max(abs(pi[i]*W[i,j]-pi[j]*W[j,i]) for i in range(n) for j in range(n))
p0=np.zeros(N)
for i in range(n): p0[idx(i,0)]=pi[i]
for M in (800,1600):
  ts=(np.arange(M)+0.5)/M*T;E=expm(L*T/M);Eh=expm(L*T/(2*M))
  p=Eh@p0;P=[]
  for m in range(M): P.append(p.copy()); p=E@p
  P=np.array(P);P=np.clip(P,1e-300,None)
  def NT(P):
    pb=P.mean(0);return np.exp(np.mean(np.sum(P*(np.log(P)-np.log(pb)),1)))
  PK=P.reshape(M,n,nk).sum(1)
  print(M,"xK",round(NT(P),6),"K",round(NT(PK),6),"mass",P.sum(1).min())
print("detailed balance residual",db,"pi",pi)
print("Gamma_max",W.sum(1).max(),"activity",sum(pi[i]*W[i].sum() for i in range(n)))
