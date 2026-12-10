"""Study AM1 packets, extra runs: antiferromagnet with both degenerate chiral modes as hands, and wider spreads.

python -m nprime.altermagnet_packets_extra OUT.json (merged into docs/results/AM_packets.json)
"""
import json, numpy as np, sys
from nprime.altermagnet_packets import best_over_T
Q=300.0; w=1.0; D=w/(2*Q); Ts=np.geomspace(5,3000,11)
out={}
rows=[]
for h,spread in ((1,0.0),(2,0.05),(2,0.15),(3,0.05),(3,0.15)):
    base=w*(1+spread*(np.arange(h)/max(h-1,1)-0.5)) if h>1 else np.array([w])
    afm=np.concatenate([base,base])          # two degenerate chiral modes per wavevector
    (N,T),_=best_over_T(afm,D,Ts)
    rows.append(dict(wavevectors=h,dispersion_spread=spread,afm_degenerate_hands=len(afm),afm_N_T=N))
    print(rows[-1],flush=True)
out['afm_degenerate_pairs']=rows
edge=[]
for h in (2,3,4):
    for r in (0.4,0.6):
        fr=w*(1+r*(np.arange(h)/(h-1)-0.5))
        (N,T),_=best_over_T(fr,D,Ts)
        edge.append(dict(h=h,design='equal',r=r,N_T=N,T_best=float(T))); print(edge[-1],flush=True)
out['wider_spread']=edge
json.dump(out,open(sys.argv[1] if len(sys.argv) > 1 else 'AM_packets_extra.json','w'),indent=1)
