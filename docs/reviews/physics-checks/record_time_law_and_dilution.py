import numpy as np
def E_of(G):
    lam=np.linalg.eigvalsh(G/np.trace(G)); lam=lam[lam>1e-15]; return -(lam*np.log(lam)).sum()
worst={}
for N in (30,100,400):
    w=0
    for p in np.linspace(0.001,1,300):
        if N*p<10: continue
        r=np.sqrt(1-p); k=np.arange(N+1); G=r**np.abs(k[:,None]-k[None,:])
        eE=np.exp(E_of(G)); w=max(w,abs(eE/(1+N*p)-1))
    worst[N]=w
print("max rel err 1+Np, Np>=10:",worst)
N=400;p=0.1;r=np.sqrt(1-p);k=np.arange(N+1);print("N400 p.1",np.exp(E_of(r**np.abs(k[:,None]-k[None,:]))))
for N,p in [(100,0.02),(100,0.05),(30,0.1),(1000,0.01)]:
    r=np.sqrt(1-p);k=np.arange(N+1);eE=np.exp(E_of(r**np.abs(k[:,None]-k[None,:])));print(N,p,eE,1+N*p,(N+1)*p)
N=3000;k=np.arange(N+1);w=0
for gt in [0.1,0.3,1,3,10,20]:
    G=np.exp(-gt/N*np.abs(k[:,None]-k[None,:]))
    eE=np.exp(E_of(G)); w=max(w,abs(eE/(1+2*gt)-1)); print("Gt",gt,eE,1+2*gt)
print("cont worst",w)
G=np.eye(2); print("T before",np.exp(E_of(G))-1)
G=np.array([[1,0,0],[0,1,1],[0,1,1.]]); print("T after idle tick",np.exp(E_of(G))-1)
n=6
for idle in (0,1,3,6,20):
    M=n+1+idle;G=np.zeros((M,M));G[:n+1,:n+1]=np.eye(n+1);G[n:,n:]=1
    print("idle",idle,"T",np.exp(E_of(G))-1)
