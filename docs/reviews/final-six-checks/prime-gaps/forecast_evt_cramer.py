"""Independent forecast quantiles (Lemma 1: first point after x0 has Delta N ~ Exp(1)) for the EVT tail law and Cramer,
x0 = p_85 + 1854; and P(first gap >= 1856 below 1.5e20), P(none below 8e20)."""
import json, math, sys, numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
d=json.load(open(sys.argv[1])); ef=d["evt_fit"]
def T_C(G,L): return (1-1/L)**(G-2)
def T_E(G,L): return min(1.0, math.exp(-(G-np.polyval(ef["m"],L))/np.polyval(ef["beta"],L)))
x0=101412319996363309069+1854
def dN(T,G,x): return quad(lambda L: math.exp(L)*T(G,L)/L, math.log(x0), math.log(x), limit=200)[0]
for name,T,key in (("EVT",T_E,"EVT"),("Cramer",T_C,"C")):
    for G in (1856,1900,2000,2200):
        q=[brentq(lambda lx: dN(T,G,math.exp(lx))-t, math.log(x0)+1e-9, math.log(x0)+10) for t in (-math.log(.9),math.log(2),-math.log(.1))]
        js=d["forecast"][key][str(G)]
        print(f"{name} G>={G}: p10/med/p90 = {math.exp(q[0])/1e20:.2f} {math.exp(q[1])/1e20:.2f} {math.exp(q[2])/1e20:.2f} e20   (JSON {js['p10']/1e20:.2f} {js['median']/1e20:.2f} {js['p90']/1e20:.2f})")
    print(f"{name}: P(gap>=1856 below 1.5e20) = {1-math.exp(-dN(T,1856,1.5e20)):.3f};  P(none below 8e20) = {math.exp(-dN(T,1856,8e20)):.3f}")
