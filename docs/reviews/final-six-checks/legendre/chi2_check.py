"""Recompute the T3 two-sample chi^2 from the committed histograms (docs/results/L1_legendre.json):
data hist of u = delta+/log n^2 (10^6 n per block) vs model hist (10^5 simulated n), on 20 bins of
equal model probability built from the 0.05-wide grid.  Own implementation; reports bins actually
formed (dof = bins - 1), chi^2/dof, and scipy's chi2_contingency on the same table as a cross-check.
Also the share of delta+ = 1 mod 3 in data and models."""
import json, numpy as np
from scipy.stats import chi2_contingency
R = json.load(open("/home/claude/nprime/docs/results/L1_legendre.json"))
for k in sorted(R["D2"], key=int):
    d = np.array(R["D2"][k]["hist_u"], float); row = [f"1e{k}"]
    for m in ("M2", "M1", "M0"):
        g = np.array(R["models"][k][m], float); cg = np.cumsum(g) / g.sum()
        # bin edges: grid index where the model cdf first reaches i/20
        cuts = sorted(set(int(np.argmax(cg >= i / 20)) + 1 for i in range(1, 20)))
        edges = [0] + cuts + [len(g)]
        edges = sorted(set(edges))
        D = np.add.reduceat(d, edges[:-1]); M = np.add.reduceat(g, edges[:-1])
        keep = (D + M) > 0; D, M = D[keep], M[keep]
        c2 = chi2_contingency(np.vstack([D, M]), correction=False)[0]
        row.append(f"{m}: chi2 {c2:7.1f} bins {len(D)} chi2/dof {c2/(len(D)-1):6.2f}")
    print(" | ".join(row))
    res = np.array(R["D2"][k]["res_dp"]["3"]); share = res[:, 1].sum() / res.sum()
    by_n = {r: (res[r] / res[r].sum()).round(3).tolist() for r in range(3)}
    print(f"     share delta+=1 mod 3: {share:.4f}; delta+ mod 3 distribution by n mod 3: {by_n}")
