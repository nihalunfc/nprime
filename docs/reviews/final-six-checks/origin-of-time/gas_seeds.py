"""Robustness of the gas seriation (paper: one run, |tau| = 1.000): 20 independent seeds, study sizes
(300 particles, 1200 snapshots), same nearest-neighbour walk and end-finding rule as described in the paper."""
import sys
import numpy as np
from scipy.stats import kendalltau
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import check_motion as cm
taus, jumps = [], []
for seed in range(20):
    rng = np.random.default_rng(seed)
    K, n = 300, 1200
    x = 0.05 * rng.random((K, 2)); snaps = []
    for _ in range(n):
        x = x + 0.04 * rng.standard_normal(x.shape); x = np.abs(x); x = 1 - np.abs(1 - x); snaps.append(x.ravel().copy())
    X = np.array(snaps); perm = rng.permutation(n); o, cl = cm.nn_walk(X[perm]); rec = perm[o]
    taus.append(abs(kendalltau(np.arange(n), rec)[0])); jumps.append(int((np.abs(np.diff(rec)) > 1).sum()))
taus = np.array(taus)
print("|tau| per seed:", np.round(taus, 3).tolist())
print("non-adjacent steps per seed:", jumps)
print(f"exact recovery (|tau|=1) in {(taus > 0.9999).sum()}/20 seeds; median |tau| {np.median(taus):.3f}")
