"""Record time when the system's own motion also tells instants apart (study record-time, open part).

History state: tick k carries a record of strength p (overlap (1-p)^(|k-l|/2)) and a system state
U^k|psi> with spectral weights w_j at frequencies omega_j. The Gram matrix is the entrywise product
G_kl = (1-p)^(|k-l|/2) * sum_j w_j e^{i omega_j (l-k)}, a Toeplitz matrix whose symbol is the
record Poisson kernel P_r (r = sqrt(1-p)) convolved with the spectral measure:
    f(theta) = sum_j w_j P_r(theta - omega_j).
Szegő's theorem gives E = ln(N+1) - <f ln f> to leading order, so the motion multiplies the record
count by exp(<P_r ln P_r> - <f ln f>). Finite-size form used here (exact at p = 0 and 1 for records):
    e^E ~= min(N + 1, (1 + N p) * exp(<P_r ln P_r> - <f ln f>)),   <g> = (1/2pi) int g dtheta.
For well-separated frequencies the factor tends to e^{H(w)} <= d (the number of system states).
    python -m nprime.record_motion -> docs/results/RT_motion.json
"""
import json
import numpy as np


def exact(N, p, om, w):
    k = np.arange(N + 1); D = k[None, :] - k[:, None]
    G = (1 - p) ** (np.abs(D) / 2) * sum(wj * np.exp(1j * o * D) for o, wj in zip(om, w))
    lam = np.linalg.eigvalsh(G / (N + 1)); lam = lam[lam > 1e-15]
    return float(np.exp(-(lam * np.log(lam)).sum()))


def formula(N, p, om, w, M=1 << 16):
    th = np.linspace(0, 2 * np.pi, M, endpoint=False); r = np.sqrt(1 - p)
    P = lambda t: (1 - r * r) / (1 - 2 * r * np.cos(t) + r * r)
    f = sum(wj * P(th - o) for o, wj in zip(om, w)); P0 = P(th)
    return float(min(N + 1, (1 + N * p) * np.exp(np.mean(P0 * np.log(P0)) - np.mean(f * np.log(f)))))


def run(trials=40, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for _ in range(trials):
        N = int(rng.choice([100, 200, 400])); p = float(10 ** rng.uniform(-2.5, -0.3)); d = int(rng.integers(1, 6))
        om = rng.uniform(0, 2 * np.pi, d); w = rng.dirichlet(np.ones(d))
        e, f = exact(N, p, om, w), formula(N, p, om, w)
        rows.append(dict(N=N, p=p, d=d, exact=e, formula=f, records_only=1 + N * p,
                         eH=float(np.exp(-(w * np.log(w)).sum())), rel_err=e / f - 1))
    err = np.abs([r["rel_err"] for r in rows])
    return dict(rows=rows, mean_abs_err=float(err.mean()), median_abs_err=float(np.median(err)), max_abs_err=float(err.max()))


if __name__ == "__main__":
    r = run()
    json.dump(r, open("docs/results/RT_motion.json", "w"), indent=1)
    print(r["mean_abs_err"], r["median_abs_err"], r["max_abs_err"])
