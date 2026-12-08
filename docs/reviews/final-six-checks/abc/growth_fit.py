"""Refit the three growth forms to the decade counts (fit 10^4..10^12, hold-out 10^13..10^18),
with both published values at 10^18 (14,482,065 Wikipedia/ABC@Home table; 14,482,059 OEIS A216370),
and compare the fitted law with the ABC@Home extension: 9,345,651 further triples with 10^18 <= c < 2^63
(de Smit's Leiden page; completeness not claimed).  Usage: python growth_fit.py"""
import math, numpy as np
base = [1, 6, 31, 120, 418, 1268, 3499, 8987, 22316, 51677, 116978, 252856, 528275,
        1075319, 2131671, 4119410, 7801334]
forms = {"power": lambda L: L, "sqrt(L/lnL)": lambda L: np.sqrt(L / np.log(L)), "sqrt(L)": lambda L: np.sqrt(L)}
for last in (14482065, 14482059):
    cnt = np.array(base + [last], float)
    L = np.arange(1, 19) * math.log(10)
    y = np.log(cnt)
    fi, ho = np.arange(3, 12), np.arange(12, 18)
    print(f"--- N(10^18) = {last}")
    for nm, g in forms.items():
        A = np.vstack([np.ones(18), g(L)]).T
        co = np.linalg.lstsq(A[fi], y[fi], rcond=None)[0]
        pr = A @ co
        err = np.abs(pr[ho] - y[ho]).max()
        ratios = np.exp(pr[ho] - y[ho])
        line = f"{nm:12s} lnA={co[0]:.3f} slope={co[1]:.4f} max|log err| hold-out={err:.4f} pred/obs {np.round(ratios,4)}"
        if nm == "sqrt(L/lnL)":
            for XX, lab in ((2.0**63, "2^63"), (1e19, "1e19"), (1e20, "1e20")):
                l = math.log(XX)
                line += f"\n    N({lab}) = {math.exp(co[0] + co[1]*math.sqrt(l/math.log(l))):,.0f}"
            l = math.log(2.0**63)
            pred63 = math.exp(co[0] + co[1]*math.sqrt(l/math.log(l)))
            known = last + 9345651
            line += f"\n    known triples with c < 2^63 (lower bound if the extension is incomplete): {known:,}; law/known = {pred63/known:.3f}"
        print(line)
    loc = np.diff(y) / math.log(10)
    print("local exponents:", np.round(loc, 3), "monotone:", bool(np.all(np.diff(loc) < 0)))
    print("implied exponent 10^18 -> 2^63 from known triples:", round(math.log((last + 9345651) / last) / math.log(2.0**63 / 1e18), 3))
