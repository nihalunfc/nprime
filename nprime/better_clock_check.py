"""Study BC1 independent checks (code shares nothing with the semi-Markov solver except the coupling file).

1. Steady tick current J from the null space of the full Lindblad generator (jumps re-inject).
2. Tick precision R from Monte Carlo quantum-jump trajectories (waiting-time method, own integrator).
Usage: python -m nprime.better_clock_check --couplings docs/results/BC1_couplings.json --out DIR
"""
import argparse, json, math, os
import numpy as np
from scipy.linalg import expm, null_space


def generator(J, gamma, sigma):
    d = len(J) + 1
    H = np.diag(J, 1).astype(complex); H = H + H.T
    Lf = np.zeros((d, d)); Lf[0, d - 1] = math.sqrt(gamma)
    Lb = np.zeros((d, d)); Lb[d - 1, 0] = math.sqrt(gamma * math.exp(-sigma))
    I = np.eye(d)
    def sup(A, B):  # vec(A X B) row-major = kron(A, B^T)
        return np.kron(A, B.T)
    G = -1j * (sup(H, I) - sup(I, H))
    for L in (Lf, Lb):
        LdL = L.conj().T @ L
        G += sup(L, L.conj().T) - 0.5 * (sup(LdL, I) + sup(I, LdL))
    return G, d


def steady_current(J, gamma, sigma):
    G, d = generator(J, gamma, sigma)
    v = null_space(G)[:, 0]
    rho = v.reshape(d, d); rho = rho / np.trace(rho)
    return float((gamma * rho[d - 1, d - 1] - gamma * math.exp(-sigma) * rho[0, 0]).real)


def mc_ticks(J, gamma, sigma, n=4000, dt=0.002, seed=7):
    d = len(J) + 1
    H = np.diag(J, 1).astype(complex); H = H + H.T
    rate = np.zeros(d); rate[d - 1] = gamma; rate[0] = gamma * math.exp(-sigma)
    U = expm(-1j * (H - 0.5j * np.diag(rate)) * dt)
    rng = np.random.default_rng(seed)
    t, K, times = 0.0, 0, []
    psi = np.zeros(d, complex); psi[0] = 1
    thr = rng.random()
    while len(times) < n:
        psi = U @ psi; t += dt
        p = float(np.vdot(psi, psi).real)
        if p <= thr:
            w = np.array([gamma * abs(psi[d - 1]) ** 2, rate[0] * abs(psi[0]) ** 2])
            fwd = rng.random() < w[0] / w.sum()
            psi = np.zeros(d, complex)
            if fwd:
                psi[0] = 1; K += 1
            else:
                psi[d - 1] = 1; K -= 1
            times.append((t, K))
            thr = rng.random()
            psi = psi
    T = np.array([x[0] for x in times]); Ks = np.array([x[1] for x in times])
    return T, Ks


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--couplings", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    opt = json.load(open(a.couplings))
    from nprime.better_clock import best_gamma, counter_law
    J = np.array(opt["16"]["J"])
    g, st, _ = best_gamma(16, 6.0, "opt", opt)
    law = counter_law(16, 6.0, g, Jk=J)
    Jss = steady_current(J, g, 6.0)
    T, Ks = mc_ticks(J, g, 6.0, n=3000, dt=0.01)
    # renewal-free estimate: block the counter path into windows of length w and use var growth
    tmax = T[-1]; w = tmax / 300
    edges = np.arange(0, tmax, w)
    Kw = np.interp(edges, T, Ks)
    inc = np.diff(Kw)
    Jmc = inc.mean() / w; Dmc = inc.var() / (2 * w)
    out = dict(gamma=g, law=law, J_lindblad_steady=Jss, J_mc=Jmc, D_mc=Dmc, R_mc=Jmc / (2 * Dmc), n_jumps=len(T),
               R_law=law["R"], rel_J=Jss / law["J"] - 1)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "BC1_independent_check.json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
