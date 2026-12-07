"""Study A1, post hoc: largest gap in each window against the Hardy-Littlewood gap law (orders 1, 2) and Cramer.
Run: python -m nprime.anomaly_maxgaps (needs the window files in /home/claude/adata or edit DATA)."""
import numpy as np, math, json, time
from nprime import anomaly_explore as ax
t=time.time()
gs,S2,A,B=ax.B_second(1000)
np.savez('/home/claude/adata/B1000.npz',g=gs,S2=S2,A=A,B=B)
print('B time',time.time()-t, flush=True)
rows=[]
for mult in (1,3):
  for k in range(11,19):
    d=np.load(f'/home/claude/adata/w_{mult}e{k}.npz'); h=d['gaps'].sum(0).astype(float)
    nz=np.nonzero(h)[0]; Gobs=int(2*nz.max()); n=h.sum()
    H=mult*10**k; L=math.log(H+5e9)
    out=dict(H=f'{mult}e{k}', L=L, n=int(n), max_gap=Gobs)
    for name,P in (('order2', S2*np.exp(-A/L+(B-A**2/2)/L**2)), ('order1', S2*np.exp(-A/L)), ('cramer', np.exp(-gs/L))):
        P=P/P.sum()
        tail=P[gs>=Gobs].sum()
        out[name+'_p_ge']=float(1-(1-tail)**n)
        cdf=np.cumsum(P)
        # expected max: median of max distribution
        F=(cdf)**n
        out[name+'_median_max']=int(gs[np.searchsorted(F,0.5)])
    rows.append(out); print(out, flush=True)
json.dump(rows, open('/home/claude/nprime/docs/results/A1_maxgaps.json','w'), indent=1)
