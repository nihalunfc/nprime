"""Adversarial climb: maximise the equilibrium time count N_T (detailed balance, steady start, readout (state,K)).
Objective uses the cell-grid MI I(c;X) which is a rigorous LOWER bound on I(t;X) (c is a function of t):
any value above ln F0 is a certified violation of the ceiling at Sigma = 0."""
import json, math, sys, os
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nprime.cp_cert import certified, F0
from multiprocessing import Pool

def build(d, x, curpat):
    E = x[:d]; B = x[d:]
    edges = []; k = 0
    for i in range(d):
        for j in range(i+1, d):
            bij = max(B[k], max(E[i], E[j]) - 5.0); c = curpat[k]; k += 1
            wij = math.exp(E[i] - bij); wji = math.exp(E[j] - bij)
            edges += [(i, j, wij, c), (j, i, wji, -c)]
    return edges

def obj(x, d, curpat, M, ro='xK'):
    E = build(d, x, curpat)
    try:
        r = certified(None, None, 1.0, M, edges=E, readout=ro)
    except Exception:
        return 0.0
    return -r["Igrid"]

RO = os.environ.get('RO', 'xK')
def climb(seed):
    rng = np.random.default_rng(seed)
    d = [3, 4, 5][seed % 3]
    npair = d*(d-1)//2
    curpat = rng.choice([-1, 0, 1], size=npair)
    if not any(curpat): curpat[0] = 1
    x0 = np.concatenate([rng.normal(0, 1.5, d), rng.normal(-1.0, 1.5, npair)])
    res = minimize(obj, x0, args=(d, curpat, 96, RO), method="Nelder-Mead",
                   options=dict(maxfev=250, xatol=1e-3, fatol=1e-6))
    E = build(d, res.x, curpat)
    fine = certified(None, None, 1.0, 512, edges=E, readout=RO)
    return dict(readout=RO, seed=seed, d=d, cur=curpat.tolist(), Ilow=fine["Igrid"], Nlow=math.exp(fine["Igrid"]),
                Nup=fine["Nup"], Sigma=fine["Sigma"], rates=[e[2] for e in E], F0=F0,
                ceiling=fine["ceiling"], violation=bool(math.exp(fine["Igrid"]) > fine["ceiling"]))

if __name__ == "__main__":
    n = int(sys.argv[1]); out = sys.argv[2]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as p:
        R = p.map(climb, range(n))
    json.dump(R, open(out, "w"))
    R.sort(key=lambda r: -r["Nlow"])
    print("best Nlow", [round(r["Nlow"], 5) for r in R[:8]], "violations", sum(r["violation"] for r in R))
    print(R[0])
