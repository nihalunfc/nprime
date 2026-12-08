"""Independent causal-entropic weighting of Lambda, variant A (Lambda changes only the causal diamond).

Weight(Lambda) = int dt SFR_obs(t) * V_diamond(t), V = (4/3) pi min(eta, eta_inf - eta)^3 (comoving),
with matter and radiation fixed per comoving volume, SFR(t) the Madau-Dickinson (2014) fit in our cosmic time,
continued past today with 1+z = 1/a. Prior flat in Lambda -> density per log Lambda proportional to Lambda * weight.
Outputs P(Lambda < Lambda_obs) and the median Lambda / Lambda_obs.
"""
import json, math, sys
import numpy as np

R = json.load(open(sys.argv[1]))
Om, h = R['p_lcdm'][0], R['p_lcdm'][1]
Or = 2.4728e-5 * (1 + 7 / 8 * (4 / 11) ** (4 / 3) * 3.044) / h**2
Lobs = 1 - Om - Or
tH = 977.792 / (100 * h)
N = np.linspace(math.log(1e-7), math.log(1e7), 40001)
a = np.exp(N)


def cumtrap(y):
    return np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(N))])


def times(L):
    E = np.sqrt(Om * a**-3 + Or * a**-4 + L)
    t = cumtrap(1 / E) * tH + a[0] ** 2 / (2 * math.sqrt(Or)) * tH          # radiation-era start
    eta = cumtrap(1 / (a * E)) + a[0] / math.sqrt(Or)
    eta_inf = eta[-1] + 1 / (a[-1] * math.sqrt(L))
    return t, eta, eta_inf


md = lambda opz: 0.015 * opz**2.7 / (1 + (opz / 2.9) ** 5.6)
t0, _, _ = times(Lobs)
sfr_of_t = lambda t: np.interp(t, t0, md(1 / a), right=0.0)
logs = np.linspace(-3, 3, 121)
W = []
for x in logs:
    L = Lobs * 10**x
    t, eta, einf = times(L)
    r = np.clip(np.minimum(eta, einf - eta), 0, None)
    W.append(np.sum(sfr_of_t(t) * 4 / 3 * math.pi * r**3 * np.gradient(t)))
pdf = 10**logs * np.array(W)
cdf = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(logs))])
cdf /= cdf[-1]
print(f'P(Lambda < Lambda_obs) = {np.interp(0, logs, cdf):.3f}; median Lambda/Lambda_obs = {10**np.interp(0.5, cdf, logs):.2f}; '
      f'pdf at the grid edges (rel. to peak): {pdf[0]/pdf.max():.1e}, {pdf[-1]/pdf.max():.1e}')
