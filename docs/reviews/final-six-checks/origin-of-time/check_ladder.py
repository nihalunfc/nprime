"""Independent check of the 'Density is not order' ladder and universe numbers (origin-of-time v2.0).

Own constants (CODATA 2018) and own formulas; no nprime import. Checks: S_max and order depth for
water, a 1.4 M_sun / 12 km neutron star at 1e6..1e9 K (degenerate neutrons, s = pi^2 k T/(p_F v_F)),
black holes, the GW150914 Kerr fraction; universe radiation entropy, per baryon, S_BH of the baryons,
de Sitter horizon entropy, order depths 32.5 and 18.0; neutron-star compactness and P(C > 1/3);
EHT Schwarzschild shadow sizes; LQC critical density; Buchdahl 4/9; Lyapunov constant.
"""
import math
import numpy as np

G, c, hb, kB = 6.67430e-11, 2.99792458e8, 1.054571817e-34, 1.380649e-23
Msun, mu, mn = 1.98847e30, 1.66053906660e-27, 1.67492749804e-27
arad = 7.5657e-16
lP = math.sqrt(hb * G / c ** 3)
Mpc = 3.085677581e22
ly = 9.4607304725808e15


def SBH(M, chi=0.0):
    return 2 * math.pi * G * M ** 2 / (hb * c) * (1 + math.sqrt(1 - chi ** 2))


def Srad(M, R):
    V = 4 / 3 * math.pi * R ** 3
    return 4 / 3 * (arad * V) ** 0.25 * (M * c * c) ** 0.75 / kB


def depth(M, R, S):
    return math.log10(max(Srad(M, R), SBH(M)) / S)


# water
M = 1.0
R = (3 / (4 * math.pi * 997)) ** (1 / 3)
S = 69.95 * (1000 / 18.015) / 8.314462618 * 6.02214076e23   # J/K/mol * mol -> k_B
print(f"water: S/k = {S:.3e}, per nucleon {S / (M / mu):.3f} (paper 0.47), D = {depth(M, R, S):.2f} (paper 4.7), "
      f"radiation term {Srad(M, R):.2e} vs S_BH {SBH(M):.2e}")

# neutron star
M, R = 1.4 * Msun, 12e3
n = (M / mn) / (4 / 3 * math.pi * R ** 3)
pF = hb * (3 * math.pi ** 2 * n) ** (1 / 3)
EF = math.sqrt((pF * c) ** 2 + (mn * c * c) ** 2)
vF = pF * c * c / EF
print(f"NS: mean density {M / (4/3*math.pi*R**3):.3e} kg/m^3, C = {G*M/(R*c*c):.3f}, S_BH = {SBH(M):.3e}")
for T in (1e9, 1e8, 1e6):
    s = math.pi ** 2 * kB * T / (pF * vF)
    print(f"  T = {T:.0e} K: s = {s:.3e} k_B/baryon, D = {depth(M, R, s * M / mn):.2f}   (paper 6.2e-3/22.3, 6.2e-4/23.3, 6.2e-6/25.3)")
print(f"  proto-NS s = 1: D = {depth(M, R, M / mn):.2f} (paper 20.1)")
# black holes
for name, Mbh, chi in (("10 Msun", 10, 0), ("GW150914 rem", 63.1, 0.69), ("Sgr A*", 4.297e6, 0), ("M87*", 6.5e9, 0)):
    Mk = Mbh * Msun
    S = SBH(Mk, chi)
    print(f"BH {name}: S/baryon {S / (Mk / mu):.3g}, D = {math.log10(SBH(Mk) / S):.3f}, "
          f"rho_mean {Mk / (4/3*math.pi*(2*G*Mk/c**2)**3):.3g}")
print(f"Kerr chi=0.69 keeps fraction {(1 + math.sqrt(1 - 0.69**2)) / 2:.4f} -> order 1-f = {1 - (1 + math.sqrt(1 - 0.69**2)) / 2:.3f} (paper 14%)")
print(f"Bekenstein bound at horizon / S_BH = {2*math.pi*(2*G*Msun/c**2)*Msun*c/hb / SBH(Msun):.6f}")

# universe
H0 = 67.4e3 / Mpc
T0 = 2.7255
Tn = kB * T0 / (hb * c)
gs = 2 + 7 / 8 * 2 * 3 * 4 / 11
s = 2 * math.pi ** 2 / 45 * gs * Tn ** 3
ngam = 2 * 1.2020569031595942 / math.pi ** 2 * Tn ** 3
R = 46.5e9 * ly
V = 4 / 3 * math.pi * R ** 3
Srad_u = s * V
nb = 6.12e-10 * ngam
print(f"universe: s0 = {s*1e-6:.1f} per cm^3, S_rad = {Srad_u:.3e} (paper 1.0e90), photons only {2*math.pi**2/45*2*Tn**3*V:.2e}, "
      f"per baryon {s / nb:.3e} (paper 1.15e10)")
rhoc = 3 * H0 ** 2 / (8 * math.pi * G)
Mb = 0.0493 * rhoc * V
print(f"  S_BH(baryons) = {SBH(Mb):.2e} (paper 6e122)")
RdS = c / (H0 * math.sqrt(0.685))
SdS = math.pi * RdS ** 2 / lP ** 2
print(f"  de Sitter (asymptotic) horizon R = {RdS/ly/1e9:.2f} Gly, S_dS = {SdS:.3e} (paper 3.3e122); "
      f"Egan-Lineweaver present event horizon 2.6e122")
print(f"  D early = {math.log10(SdS / Srad_u):.2f} (paper 32.5); D now = {math.log10(SdS / (Srad_u + 3.1e104)):.2f} (paper 18.0); "
      f"vs E-L 2.6e122: {math.log10(2.6e122/Srad_u):.2f}, {math.log10(2.6e122/3.1e104):.2f}")
print(f"  zeta_rms = sqrt(A_s) = {math.sqrt(2.10e-9):.2e} (paper 4.6e-5)")

# neutron-star compactness, independent split-normal MC
rng = np.random.default_rng(1)
GMc2 = G * Msun / c ** 2
for name, m, ml, mh, r, rl, rh in (("J0030 Riley", 1.34, .16, .15, 12.71, 1.19, 1.14),
                                   ("J0740 Salmi", 2.073, .069, .069, 12.49, .88, .28),
                                   ("J0437 Choudhury", 1.418, .037, .037, 11.36, .63, .95),
                                   ("J1231 Salmi", 1.04, .03, .05, 12.6, .3, .3)):
    z1, z2 = rng.standard_normal(10 ** 6), rng.standard_normal(10 ** 6)
    Ms = m + np.where(z1 < 0, ml, mh) * z1
    Rs = r + np.where(z2 < 0, rl, rh) * z2
    C = GMc2 * Ms / (Rs * 1e3)
    print(f"{name}: C median {np.median(C):.3f} (16-84: {np.percentile(C,16):.3f}-{np.percentile(C,84):.3f}), "
          f"P(C>1/3) = {np.mean(C > 1/3):.1e}, rho/2.7e17 = {np.median(Ms*Msun/(4/3*math.pi*(Rs*1e3)**3))/2.7e17:.2f}")

# EHT shadows
for name, Mm, Dk in (("Sgr A* Keck", 3.951e6, 7.953), ("Sgr A* VLTI", 4.297e6, 8.277), ("M87*", 6.5e9, 16.8e3)):
    th = GMc2 * Mm / (Dk * 1e3 * 3.085677581e16) * 180 / math.pi * 3600e6
    print(f"{name}: theta_g = {th:.3f} uas, shadow 6 sqrt3 theta_g = {6*math.sqrt(3)*th:.1f} uas")

g = 0.2375
print(f"LQC rho_c / rho_Pl = sqrt3/(32 pi^2 gamma^3) = {math.sqrt(3)/(32*math.pi**2*g**3):.4f} (paper 0.41)")
print(f"Gauss map Lyapunov pi^2/(6 ln 2) = {math.pi**2/(6*math.log(2)):.4f} (paper 2.3731)")
print(f"ln(Hubble length / Planck length) = {math.log(c/H0/lP):.1f} (paper ~140); ln(140)/0.62 = {math.log(140)/0.62:.2f} epochs")
