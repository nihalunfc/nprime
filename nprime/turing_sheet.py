"""Turing onset on a two-dimensional sheet (study T2, open part "two-dimensional sheets").

Same Brusselator (a = 1.5, D_u = 1, D_v = 10) and chemical Langevin equation as R3, on a
16 x 16 periodic square lattice (256 sites, the same count as the 256-site ring).

Question: does the onset rule Omega* ~ eps^-(2 beta + gamma_eff) carry over to a sheet?
In 2D the critical modes form a ring |q| = q_c, the Brazovskii sum still gives gamma_eff = 1/2,
but the quadratic nonlinearity couples three modes at 120 degrees (hexagons), which can make
the onset subcritical: then beta = 1/2 fails, the amplitude jumps, and the twin test sees a
shallower law. The run measures Omega*(eps), the amplitude law A^2(eps) at large Omega and a
deterministic hysteresis test below threshold.

    python -m nprime.turing_sheet -> docs/results/T2_sheet.json
"""
import json
import time
from pathlib import Path

import numpy as np

from .turing import (onset_scan, twin_omega, fit_exponent, spectral_prediction, hysteresis_scan,
                     laplacian_spectrum, b_threshold)


def grid_graph(M):
    """M x M periodic square lattice as CSR (4 neighbours)."""
    N = M * M
    indptr = np.arange(0, 4 * N + 1, 4, dtype=np.int64)
    idx = np.empty(4 * N, np.int64)
    for i in range(M):
        for j in range(M):
            s = i * M + j
            idx[4 * s:4 * s + 4] = [((i - 1) % M) * M + j, ((i + 1) % M) * M + j,
                                    i * M + (j - 1) % M, i * M + (j + 1) % M]
    return indptr, idx


def run(M=16, eps_list=(0.02, 0.035, 0.05, 0.08, 0.12, 0.2, 0.3), omegas=None, seeds=(0, 1)):
    t0 = time.time()
    g = grid_graph(M)
    if omegas is None:
        omegas = np.logspace(1, 7, 25)
    sc = onset_scan(g, list(eps_list), omegas, list(seeds))
    tw4, tw2 = twin_omega(sc, 4.0), twin_omega(sc, 2.0)
    big = max(omegas)
    amp2 = [float(np.mean([r["var"] for r in sc["rows"] if r["eps"] == e and r["sign"] == 1
                           and r["omega"] == big])) for e in eps_list]
    pa = np.polyfit(np.log(eps_list), np.log(amp2), 1)
    qs = laplacian_spectrum(*g)
    hyst = hysteresis_scan(g, [-0.02, -0.05, -0.1], T_=1500.0)
    return dict(M=M, n=M * M, bc=b_threshold(qs), eps=list(eps_list),
                omega_star_4x=[t["omega_star"] for t in tw4], omega_star_2x=[t["omega_star"] for t in tw2],
                fit_4x=fit_exponent(list(eps_list), [t["omega_star"] for t in tw4]),
                fit_2x=fit_exponent(list(eps_list), [t["omega_star"] for t in tw2]),
                amp2=amp2, amp2_slope=float(pa[0]),
                spectral=spectral_prediction(g, list(eps_list), amp2, 4.0),
                hysteresis=hyst, rows=sc["rows"], seconds=time.time() - t0)


if __name__ == "__main__":
    r = run()
    out = Path(__file__).resolve().parents[1] / "docs" / "results" / "T2_sheet.json"
    out.write_text(json.dumps(r, indent=1))
    print({k: r[k] for k in ("bc", "omega_star_4x", "fit_4x", "fit_2x", "amp2", "amp2_slope", "seconds")})
    print(r["hysteresis"])


def growing_ring(eps_list=(0.001, 0.003, 0.01, 0.03, 0.1, 0.3), Mmax=400):
    """A tissue that grows one cell at a time (a ring of M sites). At b = b_c(inf)(1 + eps) a
    pattern is possible once some ring mode is unstable: M*(eps) = smallest M from which every larger
    ring is unstable. Finite rings miss the critical wavenumber by up to half a mode spacing, so
    b_c(M) - b_c(inf) ~ M^-2 and M* ~ eps^-1/2. Also records the unstable mode number at M*."""
    from .turing import ring_graph, bc_inf
    b_inf = bc_inf()
    bcs = {}
    for M in range(3, Mmax + 1):
        bcs[M] = b_threshold(laplacian_spectrum(*ring_graph(M)))
    out = []
    for e in eps_list:
        b = b_inf * (1 + e)
        bad = [M for M in bcs if bcs[M] > b]
        Ms = (max(bad) + 1) if bad else 3
        first = min(M for M in bcs if bcs[M] <= b)
        out.append(dict(eps=e, M_first=first, M_always=Ms))
    es = np.array(eps_list); Ma = np.array([o["M_always"] for o in out], float)
    slope = float(np.polyfit(np.log(es), np.log(Ma), 1)[0])
    return dict(b_inf=b_inf, rows=out, slope=slope, bc_by_M={str(k): v for k, v in bcs.items() if k <= 60})
