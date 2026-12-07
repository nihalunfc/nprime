import json, math, numpy as np, time
from nprime.goldbach_theory import predicted_fano, q_table
R = json.load(open("GB1_goldbach.json"))
Q = q_table(int(1.1e8))
out = {}
for X, rows in R["Fy"].items():
    res = []
    for r in rows:
        if r["y"] > 1.0e8: continue
        p = predicted_fano(float(X), r["y"], Q)
        res.append({"y": r["y"], "F_meas": r["F"], "F_pred": p["F_pred"]})
        print(X, r["y"], round(r["F"], 3), round(p["F_pred"], 3), round((1 - p["F_pred"]) / (1 - r["F"]), 3), flush=True)
    out[X] = res
json.dump(out, open("gb_theory.json", "w"), indent=1)
