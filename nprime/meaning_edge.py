"""E3/E11 follow-up: the spectral edge of quadratic-symbol matrices up to n = 20,000.

M[i, j] = (q_j / q_i) for the first n primes q = 1 (mod 4) (Legendre) or square-free q = 1 (mod 4)
(Jacobi, normalised by the density of non-zero entries). Edge = max |eigenvalue| / sqrt(n * density).
The extreme eigenvalues come from Lanczos (scipy eigsh) on a float32 copy, so n = 20,000 fits in memory.
A random symmetric +-1 matrix has edge 2 - O(n^(-2/3)).
    python -m nprime.meaning_edge   -> docs/results/M13_edge_deficit.json
"""
import json, math, sys, time
import numpy as np
import numba
from scipy.sparse.linalg import eigsh, LinearOperator
from .meaning import _jacobi


@numba.njit(parallel=True, cache=True)
def _matrix(P):
    n = len(P)
    S = np.zeros((n, n), np.float32)
    for i in numba.prange(n):
        for j in range(n):
            if i != j:
                S[i, j] = _jacobi(P[j], P[i])
    return S


def _edge(S, dens):
    op = LinearOperator(S.shape, matvec=lambda v: S @ v.astype(np.float32), dtype=np.float32)
    hi = eigsh(op, k=1, which='LA', tol=1e-6, return_eigenvectors=False)[0]
    lo = eigsh(op, k=1, which='SA', tol=1e-6, return_eigenvectors=False)[0]
    n = S.shape[0]
    return float(max(abs(hi), abs(lo)) / math.sqrt(n * dens)), float(hi / math.sqrt(n * dens)), float(lo / math.sqrt(n * dens))


def run(sizes=(4000, 8000, 12000, 16000, 20000), random_sizes=(4000, 20000)):
    from sympy import primerange, factorint
    t0 = time.time()
    P = np.array([p for p in primerange(5, 600000) if p % 4 == 1], np.int64)
    Q = np.array([m for m in range(5, 120000, 4) if all(e == 1 for e in factorint(m).values())], np.int64)
    assert len(P) >= max(sizes) and len(Q) >= max(sizes)
    rows = []
    for n in sizes:
        S = _matrix(P[:n]); e, hi, lo = _edge(S, 1.0); del S
        T = _matrix(Q[:n]); dens = float((T != 0).sum() / (n * (n - 1))); f, fhi, flo = _edge(T, dens); del T
        rows.append(dict(n=n, prime_edge=e, prime_hi=hi, prime_lo=lo, squarefree_edge=f, squarefree_density=dens))
        print(rows[-1], round(time.time() - t0), flush=True)
    rnd = []
    for n in random_sizes:
        rng = np.random.default_rng(n)
        R = np.triu(rng.choice(np.array([-1, 1], np.float32), (n, n)), 1); R = R + R.T
        rnd.append(dict(n=n, edge=_edge(R, 1.0)[0])); del R
        print(rnd[-1], flush=True)
    return dict(rows=rows, random=rnd, seconds=round(time.time() - t0, 1))


if __name__ == '__main__':
    r = run()
    json.dump(r, open('docs/results/M13_edge_deficit.json', 'w'), indent=1)
