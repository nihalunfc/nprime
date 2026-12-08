"""Independent H1/H2 for Cramer's model and the post hoc extreme-value (Gumbel) tail law, from the formulas in the paper:
 N_G(x) = int_2^x T(G; log t) dt/log t ;  U_k = N_{G_k}(p_k) ;  z = (mean ln U + gamma)/(pi/sqrt(6)/sqrt(n)).
 Cramer: T = (1-1/L)^(G-2).  EVT: T = min(1, exp(-(G-m(L))/beta(L))), beta, m from evt_fit in M1_maxgaps.json."""
import json, math, sys, numpy as np
from scipy.integrate import quad
d=json.load(open(sys.argv[1])); ef=d["evt_fit"]
def T_C(G,L): return (1-1/L)**(G-2) if L>1 else 1.0
def T_E(G,L):
    b=np.polyval(ef["beta"],L); m=np.polyval(ef["m"],L); return min(1.0, math.exp(-(G-m)/b))
def N(T,G,x,L0=math.log(2)):
    f=lambda L: math.exp(L)*T(G,L)/L
    Lx=math.log(x); pts=np.linspace(L0,Lx,400)
    return sum(quad(f,a,b,limit=200)[0] for a,b in zip(pts[:-1],pts[1:]))
recs=[r for r in d["records"] if 19<=r["k"]<=80]
for name,T,key in (("Cramer",T_C,"C"),("EVT",T_E,"EVT")):
    lu=np.array([math.log(N(T,r["g"],int(r["p"]),2.5)) for r in recs])
    z=(lu.mean()+0.5772156649)/(math.pi/math.sqrt(6)/math.sqrt(len(lu)))
    u=math.exp(-(N(T,1724,1e20,2.5)-N(T,1724,2.0**64,2.5)))
    print(f"{name}: n={len(lu)} mean lnU={lu.mean():.3f} z={z:.2f} (JSON {d['H1'][key]['mean_lnU']:.3f}, {d['H1'][key]['z']:.2f});  H2 u=P(max<1724)={u:.3g} (JSON {d['H2'][key]['u']:.3g})")
# Gumbel scale at the paper's heights
for L in (30.6,40.75): print("EVT beta(L=%.2f)=%.2f"%(L,np.polyval(ef['beta'],L)), " Cramer beta_eff=-1/log(1-1/L)=%.2f"%(-1/math.log(1-1/L)))
