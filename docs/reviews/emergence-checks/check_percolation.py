"""Independent check (review 2026-12-08) of the block-percolation paragraph of Sec. 5 in
"When is something emergent?" v2.0. Does not import nprime. K=400 blocks of n=1000 nodes,
Poisson inside (c_in) and between (c_out) blocks; share of local giants joined in one component
against the Erdos-Renyi giant fraction of mu = n S1^2 c_out."""
import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import brentq

rng = np.random.default_rng(5)
K, n = 400, 1000


def er_giant(c):
    return 0.0 if c <= 1 else brentq(lambda s: s - 1 + math.exp(-c * s), 1e-12, 1)


def run(cin, mu):
    S1 = er_giant(cin)
    cout = mu / (n * S1**2)
    N = K * n
    m_in = rng.poisson(cin * n / 2, K)
    rows, cols = [], []
    for b in range(K):
        a = rng.integers(0, n, (m_in[b], 2)) + b * n
        rows.append(a[:, 0]); cols.append(a[:, 1])
    m_out = rng.poisson(cout * n * (K - 1) / 2 * K / K)   # mean degree c_out counted per node over other blocks
    u = rng.integers(0, N, m_out)
    v = rng.integers(0, N, m_out)
    keep = (u // n) != (v // n)
    rows.append(u[keep]); cols.append(v[keep])
    r = np.concatenate(rows); c = np.concatenate(cols)
    A = coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    # local giants: components using inside edges only
    Ai = coo_matrix((np.ones(sum(len(x) for x in rows[:-1])), (np.concatenate(rows[:-1]), np.concatenate(cols[:-1]))), shape=(N, N))
    _, li = connected_components(Ai, directed=False)
    giant_label = np.empty(K, dtype=np.int64)
    for b in range(K):
        lab = li[b * n:(b + 1) * n]
        giant_label[b] = np.bincount(lab).argmax()
    _, lab = connected_components(A, directed=False)
    gl = lab[giant_label]  # global component of each local giant's representative
    rep = np.array([b * n + np.flatnonzero(li[b * n:(b + 1) * n] == giant_label[b])[0] for b in range(K)])
    gl = lab[rep]
    share = np.bincount(gl).max() / K
    return share, er_giant(mu)


devs_hi, devs_lo = [], []
for cin in (2.0, 3.0, 5.0):
    out = []
    for mu in (0.4, 0.6, 1.5, 2.0, 3.0):
        sh = [run(cin, mu)[0] for _ in range(6)]
        p = er_giant(mu)
        (devs_hi if mu >= 1.5 else devs_lo).append(abs(np.mean(sh) - p))
        out.append("mu=%.1f %.3f/%.3f" % (mu, np.mean(sh), p))
    print("c_in=%.0f  merged share (mean of 6) / ER prediction: %s" % (cin, "  ".join(out)), flush=True)
print("mean |deviation|: mu>=1.5 %.3f   mu<=0.6 %.3f" % (np.mean(devs_hi), np.mean(devs_lo)))
