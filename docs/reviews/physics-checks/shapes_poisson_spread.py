import numpy as np, math
from nprime.shapes_tiling import number_variance, poisson, triangular
Rc=63.242104012274375; radii=np.geomspace(1.0,Rc/4,14); m=radii>2.5
for s in range(6):
    P=poisson(Rc,seed=s); v=number_variance(P,Rc,radii,nwin=10000,seed=s)
    print('poisson',s,round(np.polyfit(np.log(radii[m]),np.log(v[m]),1)[0],3))
rng=np.random.default_rng(0)
for s in range(4):
    P=triangular(Rc+5); th=rng.random()*np.pi; c,sn=np.cos(th),np.sin(th); P=P@np.array([[c,-sn],[sn,c]])+rng.random(2)
    P=P[np.hypot(*P.T)<Rc]; v=number_variance(P,Rc,radii,nwin=10000,seed=s)
    print('lattice',s,round(np.polyfit(np.log(radii[m]),np.log(v[m]),1)[0],3))
