"""Careful GEV MLE (profile over xi on a grid, loc/scale optimised by Nelder-Mead) for the recomputed windows,
to see whether the scipy default raw fit (study code) or the standardised fit finds the maximum."""
import sys, json, numpy as np, warnings
from scipy.stats import genextreme
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
d=json.load(open(sys.argv[1])); ref={g["H"]:g for g in d["gev"]}
out=[]
for f in sys.argv[2:]:
    z=np.load(f); H=int(z["H"])
    for seed in (2,3,4):
        x=z["gmax"]+np.random.default_rng(seed).uniform(-1,1,z["gmax"].size)
        def nll(xi):
            r=minimize(lambda p: -genextreme.logpdf(x,-xi,p[0],abs(p[1])).sum(),[x.mean()-0.45*x.std(),0.78*x.std()],method="Nelder-Mead",options=dict(xatol=1e-6,fatol=1e-8,maxiter=4000))
            return r.fun
        grid=np.linspace(-0.5,0.4,91); ll=np.array([nll(v) for v in grid]); i=ll.argmin()
        # 95% profile interval
        ok=grid[ll<=ll[i]+1.92]
        print(f"H={H:.0e} seed {seed}: xi_hat={grid[i]:+.2f}, profile 95% [{ok.min():+.2f},{ok.max():+.2f}]  (JSON xi {ref[H]['xi']:+.3f})")
        if seed==2: out.append(grid[i])
