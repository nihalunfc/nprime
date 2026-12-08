"""Independent LCDM numbers for Section 4 (and the ledger of Sec. 3.3) of the cosmology paper v2.0.

Inputs: the BAO+CMB+SN LCDM posterior medians from C2_entropy_optimisation.json (Omega_m, h), nothing else from nprime.
Radiation: photons (T = 2.7255 K) plus N_eff = 3.044 massless neutrinos, as the paper's model section states.
"""
import json, math, sys
import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.integrate import quad

R = json.load(open(sys.argv[1]))
Om, h = R['p_lcdm'][0], R['p_lcdm'][1]
Og = 2.4728e-5 / h**2                       # Omega_gamma for T=2.7255 K
Or = Og * (1 + 7 / 8 * (4 / 11) ** (4 / 3) * 3.044)
OL = 1 - Om - Or
print(f'Omega_m={Om:.5f} h={h:.5f} Omega_r={Or:.4e} Omega_L={OL:.5f}')

# ---- acceleration onset and horizon-entropy inflection, exact derivatives
N = sp.symbols('N')
E2 = Or * sp.exp(-4 * N) + Om * sp.exp(-3 * N) + OL
E = sp.sqrt(E2)
q = -1 - sp.diff(E, N) / E                  # q = -1 - dlnH/dlna
S = 1 / E2
Sdot = E * sp.diff(S, N)                    # dS/dt in units of H0
Sddot = E * sp.diff(Sdot, N)
fq = sp.lambdify(N, q); fS = sp.lambdify(N, Sddot)
Nacc = brentq(fq, -1.0, 0.0); Ninf = brentq(fS, -1.0, 0.0)
zacc, zinf = math.exp(-Nacc) - 1, math.exp(-Ninf) - 1
OLinf = OL / float(E2.subs(N, Ninf))
print(f'z_acc = {zacc:.5f}, z_infl = {zinf:.5f}, z_infl - z_acc = {zinf - zacc:.2e}, Omega_L at inflection = {OLinf:.6f}')
# without radiation
E2n = Om * sp.exp(-3 * N) + (1 - Om); En = sp.sqrt(E2n)
qn = sp.lambdify(N, -1 - sp.diff(En, N) / En)
Sn = 1 / E2n; Sdn = En * sp.diff(Sn, N); Sddn = sp.lambdify(N, En * sp.diff(Sdn, N))
a1, a2 = brentq(qn, -1, 0), brentq(Sddn, -1, 0)
print(f'  no radiation: z_acc = {math.exp(-a1)-1:.6f}, z_infl = {math.exp(-a2)-1:.6f}')

# ---- Fisher-Rao length on the simplex, metric sum dOmega^2/Omega
def fracs(lna):
    a = np.exp(lna)
    r, m, L = Or * a**-4, Om * a**-3, OL * np.ones_like(a)
    t = r + m + L
    return np.vstack([r / t, m / t, L / t])
lna = np.linspace(math.log(1e-9), math.log(1e5), 200001)
X = fracs(lna)
y = 2 * np.sqrt(X)                          # embedding on the sphere of radius 2
seg = np.sqrt(((np.diff(y, axis=1)) ** 2).sum(0))   # chord lengths -> arc length
L = np.concatenate([[0], np.cumsum(seg)])
Ltot = L[-1]
today = float(np.interp(0.0, lna, L))
half = float(np.interp(Ltot / 2, L, lna))
print(f'Fisher-Rao length = {Ltot:.4f} = {Ltot/math.pi:.4f} pi; geodesic between ends = {2*math.acos(np.sum(np.sqrt(X[:,0]*X[:,-1]))):.4f}; '
      f'fraction before today = {today/Ltot:.4f}; z at half length = {math.exp(-half)-1:.2f}')

# ---- greedy vs bounded: ln S_H(t)/S_H(today) at +10, +100 Gyr for constant w after today
tH = 977.792 / (100 * h)                    # Gyr per 1/H0
for wv in (-1.0, -0.9, -0.8, -2 / 3, -1 / 3, 0.0):
    Ew = lambda a: math.sqrt(Om * a**-3 + Or * a**-4 + OL * a ** (-3 * (1 + wv)))
    t_of = lambda a: quad(lambda x: 1 / (x * Ew(x)), 1, a, limit=200)[0] * tH
    out = []
    for T in (10.0, 100.0):
        aT = brentq(lambda a: t_of(a) - T, 1.0, 1e6)
        out.append(-2 * math.log(Ew(aT)))
    print(f'  w={wv:+.3f}: lnS(+10Gyr)={out[0]:.3f}  lnS(+100Gyr)={out[1]:.3f}')

# ---- ledger: horizon entropy, de Sitter entropy, ticks, de Sitter temperature
c, G, hbar, kB = 2.99792458e8, 6.67430e-11, 1.054571817e-34, 1.380649e-23
Mpc = 3.0856775814913673e22
H0 = 100 * h * 1e3 / Mpc
Lp2 = hbar * G / c**3
SH = math.pi * (c / H0) ** 2 / Lp2
SdS = SH / OL
print(f'S_H = {SH:.3e}, S_dS = {SdS:.3e}, ratio = {SH/SdS:.4f}; ticks today = {1/(H0*math.sqrt(Lp2/c**2)):.3e} '
      f'(sqrt(S_H/pi) = {math.sqrt(SH/math.pi):.3e}); ticks dS = {math.sqrt(SdS/math.pi):.3e}')
print(f'T_dS = {hbar*H0*math.sqrt(OL)/(2*math.pi*kB):.2e} K')
# matter in the observable universe: comoving distance to z = 1500
chi = quad(lambda z: 1 / math.sqrt(Or * (1 + z) ** 4 + Om * (1 + z) ** 3 + OL), 0, 1500, limit=400)[0] * c / H0
M = Om * 3 * H0**2 / (8 * math.pi * G) * 4 / 3 * math.pi * chi**3
Sbh = 4 * math.pi * G * M**2 / (hbar * c)
print(f'chi(1500) = {chi/Mpc/1e3:.2f} Gpc, M = {M/1.98847e30:.3e} Msun, S_BH(M) = 10^{math.log10(Sbh):.2f}')
S_then = 2.03e88 + 1.93e88
S_now = S_then + 3.5e78 + 5.9e97 + 3.1e104
print(f'log10 S/Smax: before stars {math.log10(S_then/Sbh):.2f}, today {math.log10(S_now/Sbh):.2f}')
print(f'odds e^-S_dS = 10^-{SdS/math.log(10):.3e}')
