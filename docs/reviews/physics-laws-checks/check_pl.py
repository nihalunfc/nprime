# Independent double-check of study PL headline numbers (shares no code with nprime/physics_laws.py)
import math, json, numpy as np
rng = np.random.default_rng(2026)
out = {}
# 1. Energy-entropy ceiling: time-average by Riemann sum of evolved states (not closed form)
viol = 0; worstMT = 0
for _ in range(300):
    d = rng.integers(2, 7); E = np.sort(rng.uniform(0, 1, d)); E -= E[0]
    psi = rng.normal(size=d) + 1j * rng.normal(size=d); psi /= np.linalg.norm(psi)
    T = 10 ** rng.uniform(-1, 2.5); ts = np.linspace(0, T, 4001)
    states = psi[None, :] * np.exp(-1j * np.outer(ts, E))
    rho = np.einsum('ti,tj->ij', states, states.conj()) / len(ts)
    ev = np.linalg.eigvalsh(rho).clip(1e-300); chi = -(ev * np.log(ev)).sum()
    p = abs(psi) ** 2; HE = -(p * np.log(p)).sum()
    viol += chi > HE + 1e-6
    dE = math.sqrt((p * E**2).sum() - (p * E).sum() ** 2)
    worstMT = max(worstMT, (math.exp(chi) - 1) / (2 * dE * T / math.pi))
out['HE_violations_300'] = int(viol); out['MT_share_max_random'] = worstMT
# mean-energy counterexample by hand: weights (1-eps, eps), gap 1, T = 20
eps, w, T = 1e-6, 1.0, 20.0
ts = np.linspace(0, T, 20001); psi = np.array([math.sqrt(1 - eps), math.sqrt(eps)])
st = psi[None, :] * np.exp(-1j * np.outer(ts, [0, w]))
rho = st.T @ st.conj() / len(ts); ev = np.linalg.eigvalsh(rho).clip(1e-300)
chi = -(ev * np.log(ev)).sum()
out['ML_counterexample_share'] = (math.exp(chi) - 1) / (2 * eps * w * T / math.pi)
# 2. Free body via log-domain convolution: I = h(ln t + ln u) - h(ln u)
def free_nt(r):
    y = np.linspace(-40, math.log(r + 15), 400001); dy = y[1] - y[0]
    fY = np.where(y <= 0, np.exp(y), 0.0)                       # ln t, t~U(0,1)
    u = np.exp(y); fW = np.exp(-0.5 * (u - r) ** 2) / math.sqrt(2 * math.pi) * u  # ln u density
    fW /= fW.sum() * dy
    hW = -(fW[fW > 0] * np.log(fW[fW > 0])).sum() * dy
    from scipy.signal import fftconvolve
    fZ = fftconvolve(fY, fW) * dy; fZ /= fZ.sum() * dy
    hZ = -(fZ[fZ > 1e-300] * np.log(fZ[fZ > 1e-300])).sum() * dy
    return math.exp(hZ - hW)
out['free_NT'] = {r: free_nt(r) for r in (30, 100, 300)}
# 3. Entropy running backwards: Monte Carlo of a biased walk window
a, mean_ds = 0.1, 1.0
kp, km = math.exp(a / 2), math.exp(-a / 2); dt = mean_ds / ((kp - km) * a)
dK = rng.poisson(kp * dt, 400000) - rng.poisson(km * dt, 400000)
out['P_back_MC_a0.1_1nat'] = float((dK < 0).mean())
# 4. Kaon floor arithmetic, laser, horizon
A = 6.6e-3; out['kaon_events'] = 0.8 * math.log(9) / (A * math.log((1 + A) / (1 - A)))
out['laser_Sr'] = 4.29e14 * math.sqrt(1 / 0.01)
# laser: simulate cycle counter with phase diffusion, check D_K = dnu/4pi
dnu = 2.0; Dphi = math.pi * dnu; t = 1.0
phi = rng.normal(0, math.sqrt(2 * Dphi * t), 200000)
out['laser_DK_ratio'] = float(np.var(phi / (2 * math.pi)) / (2 * t) / (dnu / (4 * math.pi)))
# 5. bead numbers
kT = 1.380649e-23 * 293; m = 2200 * 4 / 3 * math.pi * (0.5e-6) ** 3
out['bead_sigma_v'] = math.sqrt(kT / m); out['ball_r'] = 1.0 / math.sqrt(kT / 1e-3)
print(json.dumps(out, indent=1))
