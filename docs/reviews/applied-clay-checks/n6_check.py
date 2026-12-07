import numpy as np, math
z=np.load('data/zeta_zeros.npy')
N=6000
isp=np.ones(N+1,bool); isp[:2]=False
for i in range(2,int(N**.5)+1):
    if isp[i]: isp[i*i::i]=False
n=np.arange(2,N+1)
def S(K):
    g=z[:K]; T=g[-1]; w=np.exp(-4*g**2/T**2)
    ln=np.log(n)
    psi=1-2/np.sqrt(n)*(np.cos(np.outer(ln,g))@w)
    return (psi-1)*4*math.sqrt(math.pi)*n/(T*ln), T
primes_le=lambda Q:[p for p in range(2,Q+1) if isp[p]]
for K in (250,500,1000,2000,5000):
    s,T=S(K)
    for Q,X in ((31,3500),):
        ps=primes_le(Q)
        rough=np.array([all(m%p for p in ps) or m<=Q for m in n])
        call=rough&(s>0.5)
        sel=n<=X
        wrong=(call!=isp[n])&sel
        fe=n[wrong][0] if wrong.any() else None
        fp=((call&~isp[n])&sel).sum(); mp=((~call&isp[n])&sel).sum()
        print(K,round(T,1),"first wrong",fe, round(fe/(T*math.log(fe)),4) if fe else None,"FP",fp,"miss",mp)
# zeros alone
s,T=S(5000)
call=s>0.5; wrong=call!=isp[n]
print("zeros alone first error",n[wrong][0],"errors<=6000",wrong.sum())
for Q in (7,31,97):
    ps=primes_le(Q); rough=np.array([all(m%p for p in ps) or m<=Q for m in n])
    call=rough&(s>0.5); wrong=call!=isp[n]
    print("Q",Q,"first",n[wrong][0],"errors",wrong.sum(),"FP",(call&~isp[n]).sum())
print("--- zeros-alone threshold first error vs K")
for K in (250,500,1000,2000,3000,4000,5000):
    s,T=S(K); call=s>0.5; wrong=call!=isp[n]; fe=n[wrong][0]
    print(K, round(T,1), fe, "T/x",round(T/fe,2), "x/(T ln x)", round(fe/(T*math.log(fe)),4))
