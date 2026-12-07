import sys; sys.path.insert(0,'.')  # needs nprime/satphase.py from study C1 (PR 65)
import numpy as np, math
from nprime import satphase as S
from multiprocessing import Pool
def task(a):
    n,al,seed,T=a; rng=np.random.default_rng(seed); s=0
    for _ in range(T):
        v,neg=S.gen_ksat(n,int(al*n),2,rng); s+=bool(S.twosat(n,v,neg))
    return (n,al,s/T)
if __name__=="__main__":
    Ns=[(2000,400),(8000,300),(32000,200),(128000,120)]
    tasks=[]
    for n,T in Ns:
        for al in np.linspace(0.7,1.3,49): tasks.append((n,float(al),int(al*1000)+n,T))
    with Pool(4) as p: R=p.map(task,tasks)
    W={}
    for n,_ in Ns:
        rows=sorted([r for r in R if r[0]==n],key=lambda r:r[1]); al=np.array([r[1] for r in rows]); P=np.array([r[2] for r in rows])
        def cr(l):
            i=np.where(P<l)[0][0]; return al[i-1]+(al[i]-al[i-1])*(P[i-1]-l)/(P[i-1]-P[i])
        W[n]=cr(.25)-cr(.75); print(n,"W=%.4f"%W[n],flush=True)
    ns=np.array(list(W)); print("slope",np.polyfit(np.log(ns),np.log(list(W.values())),1)[0])
