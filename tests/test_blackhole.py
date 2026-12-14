import math

import numpy as np

from nprime.blackhole import (entropy, evaporate, haar_unitary, hawking_chi_exact, hawking_rhos,
                              holevo_register, local_rhos, rho_first, syk_hamiltonian)


def test_hawking_formula_matches_matrix():
    for n in range(1, 7):
        assert abs(hawking_chi_exact(n) - holevo_register(n, hawking_rhos(n), list(range(n + 1)))) < 1e-12


def test_page_curve_ends_pure_and_symmetric():
    rng = np.random.default_rng(3)
    n = 6
    st = evaporate(n, rng, scrambler=lambda m, k: haar_unitary(2 ** m, rng))
    assert abs(np.linalg.norm(st[-1]) - 1) < 1e-12
    assert entropy(rho_first(st[n], n)) < 1e-9
    # S(R_k) = S(interior) for a pure state
    k = 3
    M = st[k].reshape(2 ** k, -1)
    assert abs(entropy(M @ M.conj().T) - entropy(M.T @ M.conj())) < 1e-9


def test_local_marginals_are_states():
    rng = np.random.default_rng(4)
    st = evaporate(4, rng, scrambler=lambda m, k: haar_unitary(2 ** m, rng))
    rh = [rho_first(st[k], k) if k else np.eye(1) for k in range(5)]
    for r in local_rhos(rh)[1:]:
        assert abs(np.trace(r).real - 1) < 1e-12
        assert np.min(np.linalg.eigvalsh(r)) > -1e-12


def test_syk_hermitian_and_scale():
    H = syk_hamiltonian(4, np.random.default_rng(0))
    assert np.allclose(H, H.conj().T)
    assert 0.01 < np.linalg.norm(H) / math.sqrt(H.shape[0]) < 10


def test_holevo_bounds():
    rng = np.random.default_rng(5)
    n = 5
    st = evaporate(n, rng, scrambler=lambda m, k: haar_unitary(2 ** m, rng))
    rh = [rho_first(st[k], k) if k else np.eye(1) for k in range(n + 1)]
    c = holevo_register(n, rh, list(range(n + 1)))
    assert -1e-12 <= c <= math.log(n + 1) + 1e-12
