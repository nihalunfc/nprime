"""Independent recheck of BH1 headline numbers (different code paths)."""
import itertools, json, math, numpy as np
R = json.load(open('/home/user/nprime/docs/results/BH1_blackhole.json'))
out = {}
# 1. Hawking chi by brute-force enumeration of the joint distribution p(t, x)
def hawk_brute(n):
    T = n + 1
    px = {}
    HXt = 0.0
    for k in range(T):
        for bits in itertools.product((0, 1), repeat=k):
            x = bits + (0,) * (n - k)
            px[x] = px.get(x, 0) + 2.0 ** -k / T
        HXt += k * math.log(2) / T
    HX = -sum(p * math.log(p) for p in px.values())
    return HX - HXt
out['hawking'] = {n: (hawk_brute(n), [r['chi_H'] for r in R['counts'] if r['n'] == n][0]) for n in (4, 8, 12)}
# 2. Page's average-entropy formula vs Haar Page curve (n=12, mean of 5 seeds)
def page_avg(m, nn):  # m <= nn dims: S = sum_{k=nn+1}^{m nn} 1/k - (m-1)/(2nn)
    return sum(1.0 / k for k in range(nn + 1, m * nn + 1)) - (m - 1) / (2 * nn)
n = 12
pc = np.mean([r['page'] for r in R['counts'] if r['n'] == n], axis=0)
dev = []
for k in range(1, n):
    a, b = 2 ** k, 2 ** (n - k)
    m, nn = min(a, b), max(a, b)
    dev.append(abs(pc[k] - page_avg(m, nn)))
out['page_formula_maxdev_n12'] = max(dev)
# 3. Unitary radiation count via an independent implementation (full-space unitaries, einsum partial traces)
def haar(d, rng):
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / math.sqrt(2)
    q, r = np.linalg.qr(z); return q * (np.diagonal(r) / abs(np.diagonal(r)))
def S(rho):
    w = np.linalg.eigvalsh(rho); w = w[w > 1e-14]; return float(-(w * np.log(w)).sum())
def chiU(n, seed):
    rng = np.random.default_rng(1000 * n + seed)
    psi = np.zeros(2 ** n, complex); psi[0] = 1
    rhos = [np.ones((1, 1))]
    for k in range(1, n + 1):
        U = np.kron(np.eye(2 ** (k - 1)), haar(2 ** (n - k + 1), rng))
        psi = U @ psi
        t = psi.reshape([2] * n)
        ax = list(range(n)); keep = list(range(k)); bra = [a + n if a < k else a for a in ax]
        rhos.append(np.einsum(t, ax, t.conj(), bra, keep + [a + n for a in keep]).reshape(2 ** k, 2 ** k))
    D = 2 ** n; rbar = np.zeros((D, D), complex); vac = np.zeros((1, 1)); 
    for k, r in enumerate(rhos):
        e0 = np.zeros((2 ** (n - k), 2 ** (n - k))); e0[0, 0] = 1
        rbar += np.kron(r, e0)
    rbar /= n + 1
    return S(rbar) - np.mean([S(r) for r in rhos])
out['chiU'] = {f'{n},{s}': (chiU(n, s), [r['chi_U'] for r in R['counts'] if r['n'] == n and r['seed'] == s][0]) for n, s in ((6, 0), (9, 2))}
# 4. Timing at k=n from Gram matrix of pure final states vs reported
out['timing_final_reported'] = [r['chi'][-1] for r in R['timing']['runs']]
print(json.dumps(out, indent=1, default=float))
