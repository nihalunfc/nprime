"""Independent check (review 2026-12-08): large-N SYK (q=4) Schwinger-Dyson solution, ground-state
entropy s0, low-temperature entropy slope c and ground energy E0 quoted in Sec. "SYK and JT gravity".
Does not import nprime. Own Matsubara solver (free-part subtraction), energy
E/N = -(J^2/4) int_0^beta G(tau)^4 dtau, entropy by integrating dS = beta dE from S(0) = ln2/2.
"""
import math
import numpy as np

J = 1.0


def solve(beta, M=2**15, G_init=None, tol=1e-11):
    k = np.arange(M)
    dtau = beta / M
    tau = (k + 0.5) * dtau
    n = np.fft.fftfreq(M, 1.0 / M).astype(int)  # 0..M/2-1, -M/2..-1 (index order of fft)
    w = (2 * n + 1) * math.pi / beta
    pre = np.exp(1j * math.pi * k / M)
    ph = np.exp(1j * math.pi * (2 * n + 1) / (2 * M))

    def to_w(x):
        return dtau * ph * M * np.fft.ifft(x * pre)

    def to_tau(xw):
        return (np.fft.fft(xw / ph) / pre / beta).real

    G0w = 1.0 / (-1j * w)
    G = 0.5 * np.ones(M) if G_init is None else G_init.copy()
    x = 0.5
    diff_old = np.inf
    for it in range(5000):
        Sw = to_w(J**2 * G**3)
        Gw = 1.0 / (-1j * w - Sw)
        Gn = to_tau(Gw - G0w) + 0.5
        diff = np.max(np.abs(Gn - G))
        if diff > diff_old:
            x *= 0.7
        diff_old = diff
        G = (1 - x) * G + x * Gn
        if diff < tol:
            break
    E = -(J**2 / 4) * np.sum(G**4) * dtau
    return E, G


betas = np.concatenate([np.linspace(0.02, 2, 60), np.linspace(2.05, 20, 180), np.linspace(20.2, 100, 400)])
Es, G = [], None
prevM = None
for b in betas:
    E, G = solve(b, G_init=G)
    Es.append(E)
Es = np.array(Es)
print("high-T check: E(beta=0.02) = %.6e  vs -beta/64 = %.6e" % (Es[0], -0.02 / 64))
bb = np.concatenate([[0.0], betas])
EE = np.concatenate([[0.0], Es])
S = math.log(2) / 2 + np.cumsum(0.5 * (bb[1:] + bb[:-1]) * np.diff(EE))
for lo in (30, 50):
    m = betas > lo
    A = np.vstack([np.ones(m.sum()), 1 / betas[m], 1 / betas[m]**2]).T
    s0, c, _ = np.linalg.lstsq(A, S[m], rcond=None)[0]
    A = np.vstack([np.ones(m.sum()), 1 / betas[m]**2, 1 / betas[m]**3]).T
    E0 = np.linalg.lstsq(A, Es[m], rcond=None)[0][0]
    print("fit beta J > %d:  s0 = %.4f  c = %.3f  E0/N = %.5f J" % (lo, s0, c, E0))
print("Kitaev's s0 for q=4: 0.2324 (Maldacena-Stanford 2016, Kitaev-Suh 2018)")
print("S(beta=100) = %.4f, E(beta=100) = %.5f" % (S[-1], Es[-1]))
