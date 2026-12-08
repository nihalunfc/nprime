# Independent recomputation of G4 headline numbers, written separately from nprime/brain_onset.py.
import numpy as np, glob, json, collections, sys
from scipy.optimize import least_squares
B=0.05
def load(p):
    z=np.load(p); ids=z['unit_ids']; loc=z['loc']
    sp=[z[f's_{i}'] for i in ids]
    tags=list(z['ep_tags']); i=tags.index('isoflurane_induction')
    ind=(z['ep_start'][i], z['ep_stop'][i]); st=np.sort(z['tr_start']); ep=z['tr_epoch']
    iso=z['tr_start'][ep=='isoflurane']
    return sp,loc,ind,st,iso
def binmat(sp, t0, t1, st):
    n=int(np.floor((t1-t0)/B)); M=np.zeros((len(sp),n),np.uint8)
    for k,s in enumerate(sp):
        j=((s[(s>=t0)&(s<t0+n*B)]-t0)/B).astype(int); M[k,j]=1
    ok=np.ones(n,bool)
    for t in st:   # bin [a,a+B) excluded if it intersects [t-0.05, t+1.0)
        a=int(np.floor((t-0.05-t0)/B)); b=int(np.ceil((t+1.0-t0)/B))
        ok[max(a,0):max(min(b,n),0)]=False
    return M, ok
def kl(a,b,K):
    pa=np.bincount(a,minlength=K)+.5; pb=np.bincount(b,minlength=K)+.5
    pa/=pa.sum(); pb/=pb.sum(); return (pa*np.log(pa/pb)).sum()
out={}
rng=np.random.default_rng(1)
for p in sorted(glob.glob(sys.argv[1]+'/*.npz')):
    sp,loc,ind,st,iso=load(p); name=p.split('/')[-1][:-4]
    first=min(s.min() for s in sp if len(s))
    segA=(first+1, ind[0]); segN=(ind[1], iso.max()+1.0)
    MA,okA=binmat(sp,*segA,st); MN,okN=binmat(sp,*segN,st)
    MA=MA[:,okA]; MN=MN[:,okN]
    rA=MA.mean(1)/B; rN=MN.mean(1)/B  # binary-rate proxy differs from spike rate; use spike counts instead
    cA=np.array([((s>=segA[0])&(s<segA[1])).sum() for s in sp])/(okA.sum()*B)
    cN=np.array([((s>=segN[0])&(s<segN[1])).sum() for s in sp])/(okN.sum()*B)
    good=[k for k in range(len(sp)) if loc[k][:1].isupper() and loc[k] not in('root','grey') and cA[k]>=0.1 and cN[k]>=0.1]
    cnt=collections.Counter(loc[good]); areas=[a for a,c in cnt.items() if c>=20]
    if len(areas)<3: continue
    res={}
    for nm,M in (('awake',MA),('anaes',MN)):
        Mb=np.array([M[[k for k in good if loc[k]==a]].sum(0) for a in areas],np.int64)
        S=Mb.sum(0); K=int(sum(cnt[a] for a in areas))+1; T=S.size
        nulls=[sum(np.roll(m,rng.integers(T)) for m in Mb) for _ in range(20)]
        C=kl(S,np.concatenate(nulls),K)
        fl=np.mean([kl(nulls[i],np.concatenate(nulls[:i]+nulls[i+1:]),K) for i in range(5)])
        R=S.var()/Mb.var(1).sum()
        res[nm]=dict(C=C-fl, Cg=0.5*(R-1-np.log(R)))
    out[name]=res
    print(name, len(areas), 'C %.3f -> %.3f'%(res['awake']['C'],res['anaes']['C']), 'Cg %.3f -> %.3f'%(res['awake']['Cg'],res['anaes']['Cg']), flush=True)
json.dump(out,open('/home/claude/check/indep.json','w'),default=float)
