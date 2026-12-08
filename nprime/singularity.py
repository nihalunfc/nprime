"""Study S2: the structure of a singularity, density against order, and the densest objects.

Asked by nihal (2026-12-08): what is the structure of a singularity, what is the densest
structure we can imagine (expected to be the lowest entropy something can reach), can it be
tested on data from the densest objects, and what still works where the usual rules break?

Parts (every number in results.json carries a status label):

  L  the entropy ladder: entropy per baryon, mean density and compactness of water, the Sun
     (Lane-Emden n=3 + Sackur-Tetrode), a white dwarf, neutron stars at several core
     temperatures, black holes and the observable universe.
  O  the order deficit  dS = S_max(M) - S  with S_max(M) = Bekenstein-Hawking entropy of a black
     hole of the same mass-energy (the most entropy that mass can hold), and the Bekenstein bound
     at the object's actual size.  Order depth = log10(S_max/S).  Density and order are separate
     axes: compactness C = GM/Rc^2 measures density, the deficit measures order.
  N  neutron stars against the compactness bounds (photon sphere 1/3, causal ~0.354, Buchdahl 4/9,
     horizon 1/2) from published NICER and GW170817 measurements.
  G  GWTC-4 (GWOSC export, 219 events): Hawking's area law as a catalog consistency check,
     entropy produced in each merger, remnant order kept as spin.
  E  EHT shadow sizes for Sgr A* and M87* against the Kerr prediction (published deviations).
  B  BKL / Mixmaster: vacuum Bianchi IX integrated toward the singularity in Hubble-normalised
     (Wainwright-Hsu) variables; the Kasner parameter u is extracted at every epoch and compared
     with the BKL map u -> u-1, 1/(u-1) (the continued-fraction / Gauss map); era statistics
     against Gauss-Kuzmin, Lyapunov exponent pi^2/(6 ln 2) per era; number of epochs that fit
     between a Hubble length and the Planck length.
  Q  loop quantum cosmology: effective Friedmann equation with the density cap
     rho_c = sqrt(3)/(32 pi^2 gamma^3) rho_Pl ~ 0.41 rho_Pl, bounce of a massless scalar.
  P  Penrose's number: S_BH(mass of the observable universe) against the radiation entropy,
     and the measured smoothness of the early universe (Planck A_s).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

# ---------------------------------------------------------------- constants (CODATA 2018, IAU)
G = 6.67430e-11
c = 2.99792458e8
hbar = 1.054571817e-34
h = 2 * math.pi * hbar
kB = 1.380649e-23
m_u = 1.66053906660e-27
m_n = 1.67492749804e-27
m_e = 9.1093837015e-31
M_sun = 1.98840987e30          # IAU nominal GM_sun / G
R_sun = 6.957e8
a_rad = 7.565723e-16          # radiation constant 4 sigma / c
l_P = math.sqrt(hbar * G / c**3)
rho_Pl = c**5 / (hbar * G**2)
Mpc = 3.0856775814913673e22
ly = 9.4607304725808e15
uas = math.pi / 180 / 3600 / 1e6

DATADIR = os.path.join(os.path.dirname(__file__), "singularity_data")

STATUS = {
    "proven": "proven (a theorem inside its stated assumptions)",
    "established": "established physics or a published measurement",
    "model": "model estimate (our calculation, simplified physics)",
    "speculative": "speculative (no data yet)",
}


# ---------------------------------------------------------------- basic entropies
def S_BH(M, chi=0.0):
    """Bekenstein-Hawking entropy in units of k_B for a Kerr black hole of mass M (kg), spin chi."""
    return 2 * math.pi * G * M * M / (hbar * c) * (1 + math.sqrt(max(0.0, 1 - chi * chi)))


def S_bekenstein(M, R):
    """Bekenstein bound 2 pi R E / (hbar c) in k_B for energy E = M c^2 inside radius R."""
    return 2 * math.pi * R * M * c / hbar


def S_radiation_max(M, R):
    """Entropy (k_B) of black-body radiation holding energy M c^2 in a sphere of radius R: the most
    entropy that energy can have in that volume without gravitational collapse."""
    V = 4 / 3 * math.pi * R**3
    return 4 / 3 * (a_rad * V) ** 0.25 * (M * c * c) ** 0.75 / kB


def S_max(M, R):
    """Most entropy mass-energy M can hold inside radius R, gravity included: the larger of
    radiation filling the volume and a black hole of the same mass (which fits when R >= 2GM/c^2)."""
    return max(S_radiation_max(M, R), S_BH(M))


def compactness(M, R):
    return G * M / (R * c * c)


def mean_density(M, R):
    return M / (4 / 3 * math.pi * R**3)


def schwarzschild_radius(M):
    return 2 * G * M / c**2


def sackur_tetrode(n, m, T, g=1.0):
    """Entropy per particle (k_B) of an ideal classical gas."""
    lam = h / math.sqrt(2 * math.pi * m * kB * T)
    return math.log(g / (n * lam**3)) + 2.5


def fermi_entropy_per_particle(n, m, T):
    """Low-temperature entropy per particle (k_B) of a degenerate ideal Fermi gas, any dispersion:
    s = pi^2 kT / (p_F v_F)."""
    pF = hbar * (3 * math.pi**2 * n) ** (1 / 3)
    E = math.sqrt((pF * c) ** 2 + (m * c * c) ** 2)
    vF = pF * c * c / E
    return math.pi**2 * kB * T / (pF * vF), pF, (E - m * c * c)


# ---------------------------------------------------------------- the Sun as an n=3 polytrope
def lane_emden3():
    from scipy.integrate import solve_ivp

    def f(x, y):
        th, dth = y
        return [dth, -max(th, 0.0) ** 3 - 2 * dth / x]

    x0 = 1e-6
    ev = lambda x, y: y[0]
    ev.terminal = True
    sol = solve_ivp(f, [x0, 10], [1 - x0 * x0 / 6, -x0 / 3], events=ev, rtol=1e-11, atol=1e-13,
                    dense_output=True, max_step=0.01)
    x1 = sol.t_events[0][0]
    return sol, x1, sol.sol(x1)[1]


def sun_entropy(X=0.70, nshell=4000):
    """Total entropy of the Sun in k_B: n=3 polytrope, fully ionised H + He ideal gas with radiation.
    Temperatures from P = rho k T / (mu m_u) (gas pressure only). Returns totals and the central state."""
    sol, x1, dth1 = lane_emden3()
    Y = 1 - X
    mu = 1 / (2 * X + 0.75 * Y)
    rho_c = mean_density(M_sun, R_sun) * x1 / (3 * (-dth1))
    alpha = R_sun / x1
    K = 4 * math.pi * G * alpha**2 * rho_c ** (2 / 3) / 4  # n=3: alpha^2 = (n+1) K rho_c^(1/n-1) / (4 pi G)
    xs = np.linspace(1e-4, x1 * (1 - 1e-6), nshell)
    th = np.clip(sol.sol(xs)[0], 1e-12, None)
    rho = rho_c * th**3
    P = K * rho ** (4 / 3)
    T = P * mu * m_u / (rho * kB)
    r = alpha * xs
    dr = np.gradient(r)
    S = 0.0
    Srad = 0.0
    nb = 0.0
    for ri, rhoi, Ti, dri in zip(r, rho, T, dr):
        dV = 4 * math.pi * ri * ri * dri
        nH = X * rhoi / m_u
        nHe = Y * rhoi / (4 * m_u)
        ne = nH + 2 * nHe
        s = nH * sackur_tetrode(nH, m_u, Ti, 2) + nHe * sackur_tetrode(nHe, 4 * m_u, Ti, 1) \
            + ne * sackur_tetrode(ne, m_e, Ti, 2)
        srad = 4 / 3 * a_rad * Ti**3 / kB
        S += (s + srad) * dV
        Srad += srad * dV
        nb += rhoi / m_u * dV
    return dict(S=S, S_rad=Srad, baryons=nb, T_c=float(T[0]), rho_c=float(rho_c), xi1=float(x1),
                mass_check=float(nb * m_u / M_sun))


# ---------------------------------------------------------------- ladder
def ladder():
    rows = []

    def add(name, M, R, S, Nb, status, note, kind="matter"):
        rows.append(dict(name=name, M_kg=M, R_m=R, S_kB=S, baryons=Nb, S_per_baryon=S / Nb,
                         rho_mean=mean_density(M, R), compactness=compactness(M, R),
                         S_max_BH=S_BH(M), S_max_radiation=S_radiation_max(M, R), S_max=S_max(M, R),
                         S_bekenstein=S_bekenstein(M, R),
                         order_fraction=1 - S / S_max(M, R),
                         order_depth=math.log10(S_max(M, R) / S), deficit_kB=S_max(M, R) - S,
                         deficit_per_baryon=(S_max(M, R) - S) / Nb,
                         status=status, note=note, kind=kind))

    # 1 kg of liquid water at 298 K: standard molar entropy 69.95 J/(mol K)
    M = 1.0
    S = 69.95 / 0.018015 * M / kB
    add("1 kg of water (298 K)", M, (3 * M / (4 * math.pi * 997)) ** (1 / 3), S, M / m_u, "established",
        "standard molar entropy 69.95 J/mol/K")
    # Earth's atmosphere? keep the ladder short and physical. The Sun:
    sun = sun_entropy()
    add("Sun", M_sun, R_sun, sun["S"], sun["baryons"], "model",
        f"n=3 polytrope, ideal H/He gas + radiation; T_c = {sun['T_c']:.3g} K")
    # white dwarf, Sirius B (Joyce et al. 2018: 1.018 M_sun, 0.008098 R_sun), C/O, T_core ~ 2e7 K
    M = 1.018 * M_sun
    R = 0.008098 * R_sun
    rho = mean_density(M, R)
    T = 2e7
    nC = 0.5 * rho / (12 * m_u)
    nO = 0.5 * rho / (16 * m_u)
    se, _, _ = fermi_entropy_per_particle(rho / (2 * m_u), m_e, T)
    s_ion = nC * sackur_tetrode(nC, 12 * m_u, T) + nO * sackur_tetrode(nO, 16 * m_u, T)
    s = s_ion + se * rho / (2 * m_u)
    Nb = M / m_u
    add("White dwarf (Sirius B)", M, R, s / (rho / m_u) * Nb, Nb, "model",
        "mean density, C/O ions as ideal gas (upper bound), degenerate electrons, T = 2e7 K")
    # neutron stars: 1.4 M_sun, 12 km, degenerate neutrons at mean density
    M = 1.4 * M_sun
    R = 12e3
    rho = mean_density(M, R)
    Nb = M / m_n
    for T, lab in ((1e11, "proto-neutron star, 1e11 K"), (1e9, "young, 1e9 K"), (1e8, "1e8 K"),
                   (1e6, "old and cold, 1e6 K")):
        sn, pF, EF = fermi_entropy_per_particle(rho / m_n, m_n, T)
        if T >= 1e11:
            # hot proto-neutron star: entropy per baryon ~1-2 from supernova simulations
            add("Neutron star (" + lab + ")", M, R, 1.0 * Nb, Nb, "established",
                "s ~ 1 k_B per baryon in core-collapse simulations (Burrows & Lattimer 1986)")
        else:
            add("Neutron star (" + lab + ")", M, R, sn * Nb, Nb, "model",
                f"degenerate neutrons at mean density, E_F = {EF / 1.602176634e-13:.0f} MeV")
    # black holes
    for name, M, chi, st in (("Black hole, 10 M_sun", 10 * M_sun, 0.0, "established"),
                             ("GW150914 remnant", 63.1 * M_sun, 0.69, "established"),
                             ("Sgr A* (4.3e6 M_sun)", 4.297e6 * M_sun, 0.0, "established"),
                             ("M87* (6.5e9 M_sun)", 6.5e9 * M_sun, 0.0, "established")):
        S = S_BH(M, chi)
        Rs = schwarzschild_radius(M)
        rows.append(dict(name=name, M_kg=M, R_m=Rs, S_kB=S, baryons=M / m_u, S_per_baryon=S / (M / m_u),
                         rho_mean=mean_density(M, Rs), compactness=0.5, S_max_BH=S_BH(M),
                         S_max_radiation=S_radiation_max(M, Rs), S_max=S_BH(M),
                         S_bekenstein=S_bekenstein(M, Rs), order_fraction=1 - S / S_BH(M),
                         order_depth=math.log10(S_BH(M) / S), deficit_kB=S_BH(M) - S,
                         deficit_per_baryon=(S_BH(M) - S) / (M / m_u), status=st,
                         note=f"Bekenstein-Hawking, spin {chi}" + (" (order is stored only in spin)" if chi else ""),
                         kind="black hole"))
    return rows, sun


# ---------------------------------------------------------------- universe and Penrose's number
def universe(H0=67.4, Om=0.315, Ob=0.0493, OL=0.685, T0=2.7255, eta=6.12e-10):
    H = H0 * 1e3 / Mpc
    rho_crit = 3 * H * H / (8 * math.pi * G)
    R_obs = 46.5e9 * ly
    V = 4 / 3 * math.pi * R_obs**3
    # radiation entropy today: photons + 3 neutrino species, g_s = 2 + 7/8*2*3*4/11 = 3.909
    gs = 2 + 7 / 8 * 6 * 4 / 11
    s = 2 * math.pi**2 / 45 * gs * (kB * T0 / (hbar * c)) ** 3     # per m^3, in k_B
    S_rad = s * V
    n_gamma = 2 * 1.2020569031595942 / math.pi**2 * (kB * T0 / (hbar * c)) ** 3
    n_b = eta * n_gamma
    Nb = n_b * V
    M_b = Ob * rho_crit * V
    M_m = Om * rho_crit * V
    R_dS = c / (H * math.sqrt(OL))
    S_dS = math.pi * R_dS**2 / l_P**2
    S_smbh = 3.1e104   # Egan & Lineweaver 2010 (model-dependent census)
    As = 2.099e-9      # Planck 2018 TT,TE,EE+lowE+lensing
    return dict(
        R_obs_m=R_obs, V_m3=V, rho_crit=rho_crit, S_rad_kB=S_rad, S_per_baryon=S_rad / Nb,
        baryons=Nb, M_baryon=M_b, M_matter=M_m, S_BH_baryons=S_BH(M_b), S_BH_matter=S_BH(M_m),
        S_dS_kB=S_dS, S_smbh_kB=S_smbh,
        penrose_log10_deficit_baryons=math.log10(S_BH(M_b)), penrose_log10_deficit_matter=math.log10(S_BH(M_m)),
        order_depth_now=math.log10(S_dS / (S_rad + S_smbh)),
        order_depth_early=math.log10(S_dS / S_rad),
        order_depth_now_vs_collapse=math.log10(S_BH(M_m) / (S_rad + S_smbh)),
        order_depth_early_vs_collapse=math.log10(S_BH(M_m) / S_rad),
        fraction_of_dS_now=(S_rad + S_smbh) / S_dS,
        A_s=As, zeta_rms=math.sqrt(As),
        status=dict(S_rad="model (standard thermal history, our integral)", S_smbh="established census, model-dependent (Egan & Lineweaver 2010)",
                    S_dS="established (Gibbons-Hawking horizon entropy for the Planck 2018 cosmology)",
                    penrose="established argument (Penrose 1979/1989); our arithmetic",
                    A_s="established measurement (Planck 2018)"))


# ---------------------------------------------------------------- neutron stars against bounds
NS_DATA = [
    # name, M, M-, M+, R km, R-, R+, reference (68% credible intervals as published)
    ("PSR J0030+0451 (Riley+2019)", 1.34, 0.16, 0.15, 12.71, 1.19, 1.14, "ApJL 887 L21"),
    ("PSR J0030+0451 (Vinciguerra+2024, PDT-U)", 1.41, 0.19, 0.20, 13.12, 1.21, 1.35, "ApJ 961 62"),
    ("PSR J0740+6620 (Salmi+2024)", 2.073, 0.069, 0.069, 12.49, 0.88, 0.28, "ApJ 974 294"),
    ("PSR J0437-4715 (Choudhury+2024)", 1.418, 0.037, 0.037, 11.36, 0.63, 0.95, "ApJL 971 L20"),
    ("PSR J1231-1411 (Salmi+2024)", 1.04, 0.03, 0.05, 12.6, 0.3, 0.3, "ApJ 976 58"),
    ("GW170817, 1.4 M_sun star (LVC 2018)", 1.40, 0.0, 0.0, 11.9, 1.4, 1.4, "PRL 121 161101 (90%)"),
]


def split_normal(rng, med, lo, hi, n):
    z = rng.standard_normal(n)
    return med + np.where(z < 0, lo, hi) * z


def neutron_stars(rng, n=200000):
    out = []
    for name, M, Ml, Mh, R, Rl, Rh, ref in NS_DATA:
        if "90%" in ref:
            Rl, Rh = Rl / 1.645, Rh / 1.645
        Ms = split_normal(rng, M, Ml, Mh, n) if Ml > 0 else np.full(n, M)
        Rs = split_normal(rng, R, Rl, Rh, n) * 1e3
        C = G * Ms * M_sun / (Rs * c * c)
        rho = Ms * M_sun / (4 / 3 * math.pi * Rs**3)
        out.append(dict(name=name, ref=ref, M=M, R_km=R, C_median=float(np.median(C)),
                        C_16=float(np.percentile(C, 16)), C_84=float(np.percentile(C, 84)),
                        rho_mean=float(np.median(rho)), rho_over_nuclear=float(np.median(rho) / 2.7e17),
                        P_above_photon_sphere=float(np.mean(C > 1 / 3)), P_above_causal=float(np.mean(C > 0.354)),
                        P_above_buchdahl=float(np.mean(C > 4 / 9)),
                        z_surface=float(1 / math.sqrt(1 - 2 * np.median(C)) - 1),
                        samples_C=C[:4000]))
    bounds = dict(photon_sphere=1 / 3, causal_limit=0.354, buchdahl=4 / 9, horizon=0.5,
                  status="proven (Buchdahl 1959, for any static perfect-fluid star with density not increasing outward); causal limit model-dependent (Lattimer & Prakash)")
    return out, bounds


# ---------------------------------------------------------------- GWTC-4 and the area law
def read_gwtc(path=None):
    path = path or os.path.join(DATADIR, "GWTC-4.txt")
    lines = open(path).read().strip().splitlines()
    head = lines[0].split()
    rows = []
    for ln in lines[1:]:
        f = ln.split()
        if len(f) < len(head):
            f += ["None"] * (len(head) - len(f))
        d = dict(zip(head, f))
        rows.append(d)
    return rows


def _num(d, k):
    v = d.get(k, "None")
    try:
        return float(v)
    except ValueError:
        return None


def final_spin_rezzolla(q, a1, a2):
    """Final spin for aligned spins, Rezzolla et al. 2008 (ApJL 674 L29); q = m2/m1 <= 1."""
    nu = q / (1 + q) ** 2
    at = (a1 + a2 * q * q) / (1 + q * q)
    s4, s5, t0, t2, t3 = -0.1229, 0.4537, -2.8904, -3.5171, 2.5763
    return at + at * nu * (s4 * at + s5 * nu + t0) + nu * (2 * math.sqrt(3) + t2 * nu + t3 * nu * nu)


def area(M, chi):
    """Horizon area in units of (G M_sun / c^2)^2 * 8 pi:  M^2 (1 + sqrt(1 - chi^2))."""
    return M * M * (1 + np.sqrt(np.clip(1 - chi * chi, 0, None)))


def gwtc_area(rng, nsamp=4000):
    rows = read_gwtc()
    ev = []
    for d in rows:
        m1, m2, mf, ce = (_num(d, "mass_1_source"), _num(d, "mass_2_source"), _num(d, "final_mass_source"),
                          _num(d, "chi_eff"))
        if None in (m1, m2, mf):
            continue
        ce = ce if ce is not None else 0.0
        lo = lambda k: abs(_num(d, k + "_lower") or 0.0) / 1.645
        hi = lambda k: abs(_num(d, k + "_upper") or 0.0) / 1.645
        M1 = split_normal(rng, m1, lo("mass_1_source"), hi("mass_1_source"), nsamp)
        M2 = split_normal(rng, m2, lo("mass_2_source"), hi("mass_2_source"), nsamp)
        MF = split_normal(rng, mf, lo("final_mass_source"), hi("final_mass_source"), nsamp)
        CE = np.clip(split_normal(rng, ce, lo("chi_eff"), hi("chi_eff"), nsamp), -0.99, 0.99)
        a, b = np.maximum(M1, M2), np.minimum(M1, M2)
        b = np.clip(b, 0.1, None)
        q = b / a
        chif = np.clip(final_spin_rezzolla(q, CE, CE), 0, 0.998)
        A0 = area(a, CE) + area(b, CE)
        Af = area(MF, chif)
        ratio = Af / A0
        # Hawking's 1971 bound on the radiated energy for these initial areas and the fitted final spin
        mf_min = np.sqrt(A0 / (1 + np.sqrt(1 - chif * chif)))
        erad = (a + b - MF) / (a + b)
        erad_max = (a + b - mf_min) / (a + b)
        unit = 2 * math.pi * G * M_sun**2 / (hbar * c)   # S_BH = unit * M^2 (1+sqrt(1-chi^2)), M in M_sun
        dS = unit * (Af - A0)
        bns = m2 < 3 and m1 < 3
        ev.append(dict(name=d["commonName"], catalog=d["catalog.shortName"], m1=m1, m2=m2, mf=mf, chi_eff=ce,
                       chi_f_fit=float(np.median(chif)), area_ratio=float(np.median(ratio)),
                       area_ratio_5=float(np.percentile(ratio, 5)), P_area_increase=float(np.mean(ratio > 1)),
                       E_rad_frac=float(np.median(erad)), E_rad_max_frac=float(np.median(erad_max)),
                       dS_kB=float(np.median(dS)), S_initial_kB=float(np.median(unit * A0)),
                       remnant_order_fraction=float(np.median(1 - (1 + np.sqrt(1 - chif**2)) / 2)),
                       has_neutron_star=bool(m2 < 3), binary_neutron_star=bool(bns)))
    bbh = [e for e in ev if not e["has_neutron_star"]]
    summ = dict(
        events=len(ev), bbh=len(bbh),
        median_area_ratio=float(np.median([e["area_ratio"] for e in bbh])),
        min_area_ratio=float(min(e["area_ratio"] for e in bbh)),
        n_median_increase=int(sum(e["area_ratio"] > 1 for e in bbh)),
        n_P_gt_0p95=int(sum(e["P_area_increase"] > 0.95 for e in bbh)),
        median_E_rad_frac=float(np.median([e["E_rad_frac"] for e in bbh])),
        n_erad_within_hawking=int(sum(e["E_rad_frac"] <= e["E_rad_max_frac"] for e in bbh)),
        total_dS_kB=float(sum(e["dS_kB"] for e in bbh)),
        median_dS_over_S=float(np.median([e["dS_kB"] / e["S_initial_kB"] for e in bbh])),
        median_remnant_order=float(np.median([e["remnant_order_fraction"] for e in bbh])),
        status="model consistency check: catalog final masses come from GR fits, so this checks the "
               "catalog against Hawking's theorem; the direct tests are GW150914 (Isi et al. 2021, 97%) and "
               "GW250114 (LVK 2025, PRL, high credibility)",
        caveats="masses, final mass and chi_eff treated as independent split normals (90% -> sigma/1.645); "
                "component spins set equal to chi_eff and aligned; final spin from Rezzolla et al. 2008")
    return ev, summ


# ---------------------------------------------------------------- EHT
def eht():
    out = []
    for name, M, D_kpc, ring, ring_err, delta, dlo, dhi, ref in (
            ("Sgr A* (Keck prior: 3.951e6 M_sun, 7.953 kpc)", 3.951e6, 7.953, 51.8, 2.3, -0.04, 0.10, 0.09,
             "EHT 2022 ApJL 930 L17"),
            ("Sgr A* (VLTI prior: 4.297e6 M_sun, 8.277 kpc)", 4.297e6, 8.277, 51.8, 2.3, -0.08, 0.09, 0.09,
             "EHT 2022 ApJL 930 L17"),
            ("M87* (6.5e9 M_sun, 16.8 Mpc)", 6.5e9, 16.8e3, 42.0, 3.0, -0.01, 0.17, 0.17,
             "EHT 2019 ApJL 875 L6; Psaltis et al. 2020 PRL 125 141104")):
        D = D_kpc * 1e3 * Mpc / 1e6
        thg = G * M * M_sun / (c * c * D) / uas
        out.append(dict(name=name, theta_g_uas=thg, shadow_schw_uas=6 * math.sqrt(3) * thg,
                        ring_uas=ring, ring_err=ring_err, delta=delta, delta_lo=dlo, delta_hi=dhi,
                        S_kB=S_BH(M * M_sun), ref=ref,
                        status="established (published EHT measurement); shadow size from GR"))
    return out


# ---------------------------------------------------------------- BKL / Mixmaster
SQ3 = math.sqrt(3)


def _bix_rhs(s, y):
    Sp, Sm, x1, x2, x3 = y
    N1, N2, N3 = (math.exp(min(x, 50.0)) for x in (x1, x2, x3))
    q = 2 * (Sp * Sp + Sm * Sm)
    Spl = ((N2 - N3) ** 2 - N1 * (2 * N1 - N2 - N3)) / 6
    Smi = (N3 - N2) * (N1 - N2 - N3) / (2 * SQ3)
    dSp = -(2 - q) * Sp - 3 * Spl
    dSm = -(2 - q) * Sm - 3 * Smi
    return [-dSp, -dSm, -(q - 4 * Sp), -(q + 2 * Sp + 2 * SQ3 * Sm), -(q + 2 * Sp - 2 * SQ3 * Sm)]


def kasner_u(Sp, Sm):
    p = sorted([(1 - 2 * Sp) / 3, (1 + Sp + SQ3 * Sm) / 3, (1 + Sp - SQ3 * Sm) / 3])
    return p[2] / p[1], p


def bkl_map(u):
    return u - 1 if u >= 2 else 1 / (u - 1)


def bianchi9_run(u0, s_end, N0=1e-6):
    from scipy.integrate import solve_ivp
    den = 1 + u0 + u0 * u0
    p1, p2, p3 = (1 + u0) / den, u0 * (1 + u0) / den, -u0 / den
    Sp = (1 - 3 * p1) / 2
    Sm = (p2 - p3) * 3 / (2 * SQ3)
    y0 = [Sp * (1 - 1e-9), Sm * (1 - 1e-9), math.log(N0), math.log(N0), math.log(N0)]
    sol = solve_ivp(_bix_rhs, [0, s_end], y0, method="DOP853", rtol=1e-12, atol=1e-14, max_step=50)
    Sg = sol.y[0] ** 2 + sol.y[1] ** 2
    N = np.exp(np.clip(sol.y[2:], -700, 50))
    K = 0.25 * (N[0] ** 2 + N[1] ** 2 + N[2] ** 2 - 2 * (N[0] * N[1] + N[1] * N[2] + N[2] * N[0]))
    mask = Sg > 1 - 1e-6
    us, ss = [], []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            k = (i + j) // 2
            us.append(kasner_u(sol.y[0][k], sol.y[1][k])[0])
            ss.append(float(sol.t[k]))
            i = j
        else:
            i += 1
    return dict(u=us, s=ss, constraint_max=float(np.max(np.abs(Sg + K - 1))),
                traj=(sol.t[::max(1, len(sol.t) // 3000)], sol.y[0][::max(1, len(sol.t) // 3000)],
                      sol.y[1][::max(1, len(sol.t) // 3000)]))


def bkl(rng, quick=False):
    ntraj = 3 if quick else 10
    s_end = 3e4 if quick else 2e5
    runs, err, pairs = [], [], []
    for _ in range(ntraj):
        u0 = 1.05 + rng.random() * 6
        r = bianchi9_run(u0, s_end)
        us = r["u"]
        for a, b in zip(us[:-1], us[1:]):
            if a > 1.0005:                       # skip near-Taub transitions
                e = abs(b - bkl_map(a)) / b
                err.append(e)
                pairs.append((a, b))
        runs.append(dict(u0=u0, epochs=len(us), u=us, s=r["s"], constraint_max=r["constraint_max"]))
    # growth of epoch onset s_n (s = -ln of the length scale, up to a constant)
    lns, idx = [], []
    for r in runs:
        s = np.array(r["s"])
        ok = s > 1
        lns += list(np.log(s[ok]))
        idx += list(np.arange(len(s))[ok])
    slope = float(np.polyfit(idx, lns, 1)[0]) if len(idx) > 3 else float("nan")
    # long run of the map itself: era statistics against Gauss-Kuzmin and the Gauss-map Lyapunov exponent
    neras = 200000 if quick else 2000000
    x = rng.random()
    ks = np.empty(neras, dtype=np.int64)
    lyap = 0.0
    for i in range(neras):
        x = max(x, 1e-15)
        y = 1 / x
        k = int(y)
        ks[i] = k
        lyap += 2 * math.log(y)
        x = y - k
        if i % 5000 == 0:            # refresh with randomness to avoid floating-point cycles
            x = (x + rng.random() * 1e-9) % 1
    kmax = 12
    emp = np.array([np.mean(ks == k) for k in range(1, kmax + 1)])
    gk = np.array([-math.log2(1 - 1 / (k + 1) ** 2) for k in range(1, kmax + 1)])
    # Planck cutoff: epochs that fit between ln(l0 / l_P)
    s_hubble = math.log(c / (67.4e3 / Mpc) / l_P)
    return dict(
        ode_transitions=len(err), ode_max_rel_err=float(max(err)) if err else None,
        ode_median_rel_err=float(np.median(err)) if err else None,
        ode_constraint_max=float(max(r["constraint_max"] for r in runs)),
        runs=[dict(u0=r["u0"], epochs=r["epochs"], u=r["u"][:40], s=r["s"][:40]) for r in runs],
        epoch_growth_ln_s_per_epoch=slope,
        eras=neras, era_len_emp=emp.tolist(), era_len_gauss_kuzmin=gk.tolist(),
        era_len_max_abs_dev=float(np.max(np.abs(emp - gk))),
        lyapunov_per_era=lyap / neras, lyapunov_exact=math.pi**2 / (6 * math.log(2)),
        s_hubble_to_planck=s_hubble,
        epochs_before_planck=float(math.log(s_hubble) / slope) if slope == slope and slope > 0 else None,
        pairs=pairs[:400],
        status=dict(ode="established (vacuum GR, our integration)", map="proven (Khalatnikov, Lifshitz, Khanin, Shchur, Sinai 1985; Barrow 1982)",
                    planck_count="model (classical GR used down to the Planck length)"))


# ---------------------------------------------------------------- LQC bounce
def lqc(gamma=0.2375):
    rho_c = math.sqrt(3) / (32 * math.pi**2 * gamma**3)   # in units of rho_Pl (hbar = c = G = 1)
    # massless scalar, flat FLRW, Planck units: v(t)^2 = v_b^2 (1 + 24 pi rho_c t^2); rho = rho_c / (1 + 24 pi rho_c t^2)
    t = np.linspace(-3, 3, 601)
    rho = rho_c / (1 + 24 * math.pi * rho_c * t * t)
    a = (1 + 24 * math.pi * rho_c * t * t) ** (1 / 6)
    # classical: rho = 1/(24 pi t^2) for a stiff fluid, a ~ |t|^(1/3)
    rho_cl = 1 / (24 * math.pi * np.where(t == 0, np.nan, t * t))
    return dict(gamma=gamma, rho_c_over_rho_Pl=rho_c, rho_c_kg_m3=rho_c * rho_Pl, rho_Pl_kg_m3=rho_Pl,
                t=t.tolist(), rho=rho.tolist(), a=a.tolist(), rho_classical=np.nan_to_num(rho_cl, nan=np.inf).tolist(),
                status="model (effective loop quantum cosmology; Ashtekar, Pawlowski & Singh 2006; Taveras 2008)")


# ---------------------------------------------------------------- run
def run(out="singularity", quick=False, log=print, paper_dir=None):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20261208)
    lad, sun = ladder()
    log(f"ladder: {len(lad)} objects; Sun S/baryon = {lad[1]['S_per_baryon']:.3g}")
    U = universe()
    ns, nsb = neutron_stars(rng)
    ev, gsum = gwtc_area(rng)
    log(f"GWTC-4: {gsum['events']} events, {gsum['bbh']} BBH, median area ratio {gsum['median_area_ratio']:.3f}")
    E = eht()
    B = bkl(rng, quick)
    log(f"BKL: {B['ode_transitions']} transitions, max rel err {B['ode_max_rel_err']:.2e}")
    Q = lqc()
    R = dict(study="S2 singularity structure: density vs order", quick=quick, ladder=lad, sun=sun,
             universe=U, neutron_stars=[{k: v for k, v in d.items() if k != "samples_C"} for d in ns],
             ns_bounds=nsb, gwtc_summary=gsum, gwtc_events=ev, eht=E, bkl=B, lqc=Q,
             constants=dict(l_P=l_P, rho_Pl=rho_Pl), status_labels=STATUS)
    from . import singularity_figs as F
    R["figures"] = F.make_all(R, ns, out)
    if paper_dir:
        R["paper_figures"] = F.paper_figs(R, ns, paper_dir)
    R["seconds"] = round(time.time() - t0, 1)
    json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
    return R
