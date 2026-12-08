"""Not an independent check: recomputes the M2 worst-case bands (tail_pred, tail_pred_blocks) of the
committed L1 results with the corrected study function nprime.legendre.m2_tail_max (each n's own
log n^2, w grid from 0.05 in steps of 0.001), leaving every other field of the JSON unchanged.
Run from the repo root: python docs/reviews/final-six-checks/legendre/update_tail_pred.py"""
import json, math, sys
import numpy as np
sys.path.insert(0, ".")
from nprime.legendre import m2_tail_max
path = "docs/results/L1_legendre.json"
R = json.load(open(path))
rng = np.random.default_rng(20261208)
N1 = R["N1"]; bsize = R["block_size"]; blocks = sorted(int(k) for k in R["D2"])
R["tail_pred"] = [m2_tail_max(max(10, 10 ** (e - 1)), 10 ** e, rng, nsamp=4000) for e in range(3, int(math.log10(N1)) + 1)]
R["tail_pred_blocks"] = [m2_tail_max(10 ** k, 10 ** k + bsize, rng, nsamp=4000) for k in blocks]
R["tail_pred_note"] = ("recomputed 2026-12-08 with per-n log n^2 and a w grid from 0.05 (step 0.001), "
                       "seed 20261208; v1.1 used a mid-range log and a grid from 0.2")
for t in R["tail_pred"] + R["tail_pred_blocks"]:
    print(t)
json.dump(R, open(path, "w"))
