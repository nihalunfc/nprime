import math, numpy as np, sys
sys.path.insert(0, '/home/user/nprime')
from nprime.blackhole import evaporate, haar_unitary, syk_hamiltonian
# timing at k=n via Gram matrix of the 4 pure final states (seed 0 route of part_timing)
n, K = 10, 4
finals = []
for td in range(1, K + 1):
    rng = np.random.default_rng(5000)
    finals.append(evaporate(n, rng, scrambler=lambda m, k: haar_unitary(2 ** m, rng), kick_step=td)[-1])
V = np.array(finals); G = V.conj() @ V.T / K
w = np.linalg.eigvalsh(G); w = w[w > 1e-14]
print('timing chi(n) via Gram:', -(w * np.log(w)).sum())
# SYK normalisation: E0/N for N=20 Majoranas (literature ~ -0.04 J at large N)
for m in (8, 10):
    E = [np.linalg.eigvalsh(syk_hamiltonian(m, np.random.default_rng(s)))[0] / (2 * m) for s in range(3)]
    print('SYK N=%d E0/N =' % (2 * m), np.mean(E))
