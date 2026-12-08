"""Jacobi time for the study's own initial data (seed 7, same draw order) with this directory's
independent integrator, at the study's sampling (4000 per side) and at coarser/finer sampling."""
import sys, math
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import check_motion as cm
for seed in (7, 77):
    for npts in (2000, 4000, 8000):
        m, t, Q, Vel = cm.system(seed, npts=npts)
        dq2 = (m[None, :, None] * np.diff(Q, axis=0) ** 2).sum((1, 2))
        Vm = np.array([cm.pot(0.5 * (a + b), m) for a, b in zip(Q[1:], Q[:-1])])
        tj = np.r_[0, np.cumsum(np.sqrt(dq2 / (-2 * Vm)))]
        err = np.abs(tj - (t - t[0])).max() / (t[-1] - t[0])
        I = (m[None, :, None] * Q ** 2).sum((1, 2)); j = int(np.argmin(I))
        CS = np.array([cm.complexity(q, m) for q in Q])
        print(f"seed {seed}, {npts} per side: Jacobi max rel error {err:.2e}; t_Janus {t[j]:.4f}; C_S at Janus {CS[j]:.3f}, ends {CS[0]:.3f} {CS[-1]:.3f}")
