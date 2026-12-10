"""Phase 6, roadmap K5: where the primes enter physics.

Euler (1737) proved that the zeta function is a product over the primes,

    zeta(s) = sum_{n>=1} n^-s = prod_{p prime} 1 / (1 - p^-s)      (s > 1),

so every physical law whose formula contains zeta(s) with s > 1 contains a
product over all primes. This module catalogues every such place we could
verify, and checks each one three ways, kept strictly apart:

1. **Maths check.** The integral or sum that the physics produces is computed
   numerically (mpmath, 30 digits) and compared with its closed form in zeta.
2. **Prime check.** zeta(s) (or the L-function) is rebuilt from the primes up
   to x = 10^2 ... 10^8 and the physical constant is recomputed from that
   product, to show how many primes the number "needs".
3. **Nature check.** Where a measurement exists, the law's prediction is
   compared with it, with the source. Where the law fails (strong coupling,
   interactions, finite size), that is recorded, not hidden.

Every entry carries a label:

* ``theorem``  : exact mathematics (the zeta value appears by proof);
* ``law``      : a physical law, tested by experiment, that contains the value;
* ``theory``   : a calculation inside an accepted theory not yet tested at that
                 order, or a theory with no experimental test (strings);
* ``model``    : an exactly solvable model that is not a description of nature;
* ``analogy``  : a structural likeness (zeta zeros and quantum chaos), not a law.

And a "route" saying how the primes get in:

* ``euler``    : zeta(s), s > 1, equals an Euler product over every prime;
* ``euler-2``  : a fermion version eta(s) = (1 - 2^(1-s)) zeta(s): the same
                 product with the factor for the prime 2 changed;
* ``L``        : a Dirichlet L-function, a product over primes weighted by a
                 character (Catalan's constant);
* ``continuation``: zeta at s <= 0 (Casimir, strings). No product converges
                 there; the value comes from the product through the
                 functional equation, so the link is real but indirect;
* ``mertens``  : Euler's gamma, tied to the primes by Mertens' third theorem;
* ``none``     : a control: a law with no zeta value in it (Wien's peak).

``nprime zetaphys --out DIR`` writes catalogue.json, results.md and figures
z01..z03 (web JPG, watermarked, gallery palette). Runs in about a minute.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .explained import _plt, _finish, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED

CREAM = INK
XS = [10**k for k in range(1, 9)]


# ---------------------------------------------------------------- constants

def physical():
    import scipy.constants as sc
    return dict(h=sc.h, hbar=sc.hbar, c=sc.c, k=sc.k, e=sc.e, sigma=sc.sigma,
                eV=sc.eV, u=sc.atomic_mass, cm=1e-2)


# ---------------------------------------------------------------- primes

def prime_logs(xmax=10**8):
    """For each checkpoint x and each s: log prod_{p<=x} (1-p^-s)^-1, and the L(2, chi4) product."""
    from .sieve import primes_between
    p = primes_between(2, xmax + 1).astype(np.float64)
    idx = {x: int(np.searchsorted(p, x, side="right")) for x in XS}

    def partial(terms):  # exactly rounded partial sums (math.fsum), so the plot shows the true tail, not float drift
        return {x: math.fsum(terms[:idx[x]]) for x in XS}
    out = {}
    for s in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
        out[s] = partial((-np.log1p(-p ** -s)).tolist())
    pi = p.astype(np.int64)
    chi = np.where(pi % 2 == 0, 0.0, np.where(pi % 4 == 1, 1.0, -1.0))
    out["L4"] = partial((-np.log1p(-chi * p ** -2.0)).tolist())
    return out, len(p)


# ---------------------------------------------------------------- catalogue

def build(logs):
    import mpmath as mp
    mp.mp.dps = 30
    K = physical()
    h, hb, c, k, e = K["h"], K["hbar"], K["c"], K["k"], K["e"]
    Z = {s: float(mp.zeta(s)) for s in (1.5, 2, 2.5, 3, 4, 5)}
    G = float(mp.catalan)

    def zp(s, x):  # zeta(s) rebuilt from primes <= x
        return math.exp(logs[float(s)][x])

    def q(f, a=0, b=mp.inf):
        return float(mp.quad(f, [a, 1, 10, b]))

    E = []

    def add(**kw):
        kw.setdefault("measured", None)
        kw.setdefault("prime_series", None)
        kw.setdefault("check", None)
        E.append(kw)

    # ---------------- blackbody radiation (photons): zeta(4), zeta(3)
    I3 = q(lambda x: x**3 / mp.expm1(x))
    sig = 2 * math.pi**5 * k**4 / (15 * h**3 * c**2)
    pref = 2 * math.pi * k**4 / (h**3 * c**2)  # sigma = pref * Gamma(4) zeta(4)
    add(id="stefan-boltzmann", field="Thermal radiation", zeta="ζ(4)", route="euler", label="law",
        name="Stefan–Boltzmann law",
        formula="σ = 2π k⁴ Γ(4) ζ(4) / (h³c²) = 2π⁵k⁴/(15h³c²)",
        why="A hot body glows. Adding up Planck's spectrum over every colour gives the integral ∫x³/(eˣ−1)dx = Γ(4)ζ(4) = π⁴/15, so the total power is σT⁴ and σ contains ζ(4) = ∏ 1/(1−p⁻⁴).",
        check=dict(what="∫₀^∞ x³/(eˣ−1) dx vs 6ζ(4)", got=I3, want=6 * Z[4]),
        value=sig, unit="W m⁻² K⁻⁴",
        measured=dict(value=K["sigma"], src="CODATA 2022 (exact since the 2019 SI redefinition, from h, c, k)",
                      note="Agreement is exact by construction: it confirms the arithmetic, not the physics. The physics test is the T⁴ law itself, checked by radiometry since Stefan (1879)."),
        prime_series=dict(s=4, values={x: pref * 6 * zp(4, x) for x in XS}, target=K["sigma"]),
        src="Planck 1900; Stefan 1879; Boltzmann 1884")

    add(id="radiation-constant", field="Thermal radiation", zeta="ζ(4)", route="euler", label="law",
        name="Radiation energy density a T⁴ (photon gas, early universe)",
        formula="u = aT⁴, a = 4σ/c = 8π⁵k⁴/(15h³c³)",
        why="The energy stored in light inside a hot oven (or the young universe) is the same sum, so it carries the same ζ(4).",
        value=4 * sig / c, unit="J m⁻³ K⁻⁴",
        prime_series=dict(s=4, values={x: 4 * pref * 6 * zp(4, x) / c for x in XS}, target=4 * sig / c),
        src="Standard; e.g. Kolb & Turner, The Early Universe")

    I2 = q(lambda x: x**2 / mp.expm1(x))
    T0 = 2.7255
    ngam = 2 * Z[3] / math.pi**2 * (k * T0 / (hb * c)) ** 3 * 1e-6
    add(id="photon-number", field="Cosmology", zeta="ζ(3)", route="euler", label="law",
        name="Number of photons in blackbody light (the CMB)",
        formula="n_γ = (2ζ(3)/π²) (kT/ħc)³",
        why="Counting photons instead of energy gives ∫x²/(eˣ−1)dx = 2ζ(3). With the measured CMB temperature 2.7255 K this says every cubic centimetre of space holds about 411 photons left from the Big Bang.",
        check=dict(what="∫₀^∞ x²/(eˣ−1) dx vs 2ζ(3)", got=I2, want=2 * Z[3]),
        value=ngam, unit="photons cm⁻³ at T = 2.7255 K",
        measured=dict(value=410.7, src="PDG Review of Particle Physics, astrophysical constants (n_γ = 410.7 (T/2.7255 K)³ cm⁻³; T₀ from COBE/FIRAS, Fixsen 2009)",
                      note="The PDG number is computed from the same law with the measured T₀; the measured part is T₀ and the Planck shape of the spectrum, which FIRAS confirmed to 50 parts per million."),
        prime_series=dict(s=3, values={x: 2 * zp(3, x) / math.pi**2 * (k * T0 / (hb * c)) ** 3 * 1e-6 for x in XS}, target=ngam),
        src="Fixsen 2009, ApJ 707, 916; PDG")

    mean_E = math.pi**4 / (30 * Z[3])
    add(id="photon-mean-energy", field="Thermal radiation", zeta="ζ(4)/ζ(3)", route="euler", label="theorem",
        name="Average photon energy in blackbody light",
        formula="⟨E⟩ = (π⁴/30ζ(3)) kT ≈ 2.701 kT",
        why="Energy per photon = (energy sum)/(number sum) = 6ζ(4)/(2ζ(3)). Given Planck's law this is pure mathematics: a ratio of two Euler products.",
        check=dict(what="I₃/I₂ (numerical integrals) vs π⁴/(30ζ(3))", got=I3 / I2, want=mean_E),
        value=mean_E, unit="× kT",
        prime_series=dict(s=3, values={x: 6 * zp(4, x) / (2 * zp(3, x)) for x in XS}, target=mean_E),
        src="Standard")

    s_per = 2 * math.pi**4 / (45 * Z[3])
    add(id="entropy-per-photon", field="Cosmology", zeta="ζ(4)/ζ(3)", route="euler", label="theorem",
        name="Entropy carried by each photon",
        formula="s/n = 2π⁴/(45ζ(3)) ≈ 3.602 k",
        why="Used to convert the measured baryon-to-photon ratio into the amount of ordinary matter in the universe.",
        value=s_per, unit="k per photon",
        prime_series=dict(s=3, values={x: 2 * math.pi**4 / (45 * zp(3, x)) for x in XS}, target=s_per),
        src="Kolb & Turner 1990")

    # Wien peak: control, no zeta
    xw = float(3 + mp.lambertw(-3 * mp.exp(-3)))
    add(id="wien-peak", field="Thermal radiation", zeta="none", route="none", label="law",
        name="Control: Wien's peak of the blackbody spectrum",
        formula="hν_peak = (3 + W(−3e⁻³)) kT ≈ 2.821 kT",
        why="Not every blackbody number has a prime inside. The peak solves x = 3(1 − e⁻ˣ), whose answer uses Lambert's W function, not zeta. It is here as a control.",
        check=dict(what="root of x − 3(1−e⁻ˣ)", got=float(mp.findroot(lambda x: x - 3 * (1 - mp.exp(-x)), 2.8)), want=xw),
        value=xw, unit="× kT", src="Wien 1893")

    # ---------------- phonons and 1D channels
    I4 = q(lambda x: x**4 * mp.exp(x) / mp.expm1(x) ** 2, 0, mp.inf)
    add(id="debye-t3", field="Solids", zeta="ζ(4)", route="euler", label="law",
        name="Debye T³ law for the heat capacity of crystals",
        formula="C = (12π⁴/5) N k (T/Θ_D)³",
        why="Sound waves in a cold crystal are a gas of phonons, like photons in an oven. The heat capacity integral ∫x⁴eˣ/(eˣ−1)²dx = 4Γ(4)ζ(4) = 4π⁴/15, so 12π⁴/5 hides ζ(4).",
        check=dict(what="∫₀^∞ x⁴eˣ/(eˣ−1)² dx vs 24ζ(4)", got=I4, want=24 * Z[4]),
        value=12 * math.pi**4 / 5, unit="(coefficient of N k (T/Θ)³)",
        measured=dict(value=None, src="Debye 1912; holds for insulators well below Θ_D/50",
                      note="Fails at higher temperature, where the real phonon spectrum is not Debye's simple sphere."),
        prime_series=dict(s=4, values={x: 216 * zp(4, x) for x in XS}, target=12 * math.pi**4 / 5),
        src="Debye 1912, Ann. Phys. 344, 789")

    I1 = q(lambda x: x / mp.expm1(x))
    g0 = math.pi**2 * k**2 / (3 * h)
    add(id="thermal-conductance-quantum", field="Nanoscale heat flow", zeta="ζ(2)", route="euler", label="law",
        name="Quantum of thermal conductance",
        formula="g₀ = π²k²T/(3h) = 2ζ(2) k²T/h",
        why="A single channel (one vibrating nano-beam, one electron path) can carry at most this much heat per kelvin. The 1D integral ∫x/(eˣ−1)dx = ζ(2) = π²/6, which is Euler's product ∏ 1/(1−p⁻²).",
        check=dict(what="∫₀^∞ x/(eˣ−1) dx vs ζ(2)", got=I1, want=Z[2]),
        value=g0, unit="W K⁻² (× T)",
        measured=dict(value=None, src="Schwab, Henriksen, Worlock & Roukes 2000, Nature 404, 974 (phonons); Jezouin et al. 2013, Science 342, 601 (electrons)",
                      note="Both measured the predicted value within their error (about 10–20%)."),
        prime_series=dict(s=2, values={x: 2 * zp(2, x) * k**2 / h for x in XS}, target=g0),
        src="Pendry 1983; Rego & Kirczenow 1998")

    # ---------------- electrons (fermions): eta(s) = (1 - 2^(1-s)) zeta(s)
    Jf = 2 * float(mp.quad(lambda x: x**2 * mp.exp(-x) / (1 + mp.exp(-x)) ** 2, [0, 1, 10, mp.inf]))
    L = math.pi**2 * k**2 / (3 * e**2)
    add(id="lorenz-number", field="Metals", zeta="η(2) = ζ(2)/2", route="euler-2", label="law",
        name="Wiedemann–Franz law (Lorenz number)",
        formula="κ/(σ_el T) = L = π²k²/(3e²)",
        why="In a metal the same electrons carry heat and current, so the two conductivities have a fixed ratio. The Sommerfeld integral ∫x²eˣ/(eˣ+1)²dx over all x equals π²/3 = 4η(2), where η is ζ with the factor for the prime 2 changed (electrons are fermions).",
        check=dict(what="∫ x²eˣ/(eˣ+1)² dx over ℝ vs 4η(2) = 2ζ(2)", got=Jf, want=2 * Z[2]),
        value=L, unit="W Ω K⁻²",
        measured=dict(value=2.23e-8, src="Copper at 0 °C, Kittel, Introduction to Solid State Physics, ch. 6",
                      note="Most pure metals are within 10% near room temperature; at intermediate temperatures, where inelastic scattering dominates, L drops well below the law."),
        prime_series=dict(s=2, values={x: 2 * zp(2, x) * k**2 / e**2 for x in XS}, target=L),
        src="Wiedemann & Franz 1853; Sommerfeld 1927")

    add(id="sommerfeld", field="Metals", zeta="η(2)", route="euler-2", label="law",
        name="Electronic heat capacity of metals (Sommerfeld γ)",
        formula="C_el = (π²/3) k² g(E_F) T",
        why="The same Fermi integral as the Lorenz number. It is why metals' heat capacity rises linearly at low temperature.",
        value=math.pi**2 / 3, unit="(coefficient)",
        prime_series=dict(s=2, values={x: 2 * zp(2, x) for x in XS}, target=math.pi**2 / 3),
        src="Sommerfeld 1928")

    seven8 = 1 - 2**-3
    neff = 3 * seven8 * (4 / 11) ** (4 / 3)
    n_nu = 0.75 * (4 / 11) * ngam
    add(id="fermion-7-8", field="Cosmology", zeta="η(4)/ζ(4), η(3)/ζ(3)", route="euler-2", label="theorem",
        name="Why fermions count 7/8 (energy) and 3/4 (number) in a hot gas",
        formula="η(4)/ζ(4) = 1 − 2⁻³ = 7/8,  η(3)/ζ(3) = 1 − 2⁻² = 3/4",
        why="Swap the Bose sum for the Fermi sum and the whole Euler product survives except the factor for p = 2. So the famous 7/8 in the early-universe count of particles is literally a change to the prime 2 alone. Relic neutrinos: 3/4 × 4/11 × n_γ ≈ 112 per cm³ per flavour.",
        check=dict(what="numerical η(4)/ζ(4)", got=float(mp.altzeta(4) / mp.zeta(4)), want=seven8),
        value=n_nu, unit="relic neutrinos cm⁻³ per flavour",
        measured=dict(value=3.044, src="N_eff, standard-model calculation (Bennett et al. 2021) vs Planck 2018 measurement 2.99 ± 0.17",
                      note=f"The pure 7/8 rule with instant decoupling gives N_eff = 3 exactly (ρ_ν/ρ_γ = {neff:.4f}); the full calculation gives 3.044 because neutrinos were still slightly coupled when electrons and positrons annihilated. That 1.5% is where the simple formula breaks."),
        prime_series=dict(s=3, values={x: 0.75 * (4 / 11) * 2 * zp(3, x) / math.pi**2 * (k * T0 / (hb * c)) ** 3 * 1e-6 for x in XS}, target=n_nu),
        src="Kolb & Turner 1990; Bennett et al. 2021, JCAP 04, 073")

    # ---------------- Bose-Einstein condensation: zeta(3/2), zeta(5/2), zeta(3)
    I12 = q(lambda x: mp.sqrt(x) / mp.expm1(x))
    m87 = 86.909180531 * K["u"]
    nden = 1e20  # atoms per m^3 (typical, 1e14 cm^-3)
    Tc = 2 * math.pi * hb**2 / (m87 * k) * (nden / Z[1.5]) ** (2 / 3)
    add(id="bec-tc", field="Cold atoms", zeta="ζ(3/2)", route="euler", label="law",
        name="Bose–Einstein condensation temperature (gas in a box)",
        formula="n λ_T³ = ζ(3/2) = 2.612…,  T_c = (2πħ²/mk)(n/ζ(3/2))^{2/3}",
        why="Cool a gas of bosons and, below T_c, atoms pile into the lowest state. The count ∫√x/(eˣ−1)dx = Γ(3/2)ζ(3/2), so the onset is set by ∏ 1/(1−p^{−3/2}), a product over primes that converges slowly. For rubidium-87 at 10¹⁴ atoms/cm³, T_c is about half a microkelvin.",
        check=dict(what="∫₀^∞ √x/(eˣ−1) dx vs Γ(3/2)ζ(3/2)", got=I12, want=float(mp.gamma(1.5)) * Z[1.5]),
        value=Tc, unit="K (Rb-87, n = 10¹⁴ cm⁻³)",
        prime_series=dict(s=1.5, values={x: 2 * math.pi * hb**2 / (m87 * k) * (nden / zp(1.5, x)) ** (2 / 3) for x in XS}, target=Tc),
        src="Einstein 1925; Anderson et al. 1995; Davis et al. 1995")

    cjump = 15 / 4 * Z[2.5] / Z[1.5]
    add(id="bec-cv", field="Cold atoms", zeta="ζ(5/2)/ζ(3/2)", route="euler", label="theorem",
        name="Heat capacity peak of an ideal Bose gas at T_c",
        formula="C_V/(Nk) = (15/4) ζ(5/2)/ζ(3/2) ≈ 1.925",
        why="The famous cusp in the heat capacity (the λ shape of liquid helium is its interacting cousin). A ratio of two Euler products.",
        value=cjump, unit="× N k",
        prime_series=dict(s=2.5, values={x: 15 / 4 * zp(2.5, x) / zp(1.5, x) for x in XS}, target=cjump),
        src="London 1938")

    add(id="bec-trap", field="Cold atoms", zeta="ζ(3)", route="euler", label="law",
        name="Condensation in a harmonic trap (real experiments)",
        formula="N = ζ(3) (kT_c/ħω̄)³,  T_c = 0.94 ħω̄ N^{1/3}/k",
        why="Real condensates sit in magnetic or laser traps, which change the density of states and swap ζ(3/2) for ζ(3).",
        value=(1 / Z[3]) ** (1 / 3), unit="(coefficient, × ħω̄N^{1/3}/k)",
        measured=dict(value=None, src="Ensher et al. 1996, PRL 77, 4984; Gerbier et al. 2004, PRL 92, 030405",
                      note="Measured T_c agrees after small, measured corrections for the finite number of atoms and their interactions (a few percent). Without those corrections the pure ζ(3) law is off by that much."),
        prime_series=dict(s=3, values={x: (1 / zp(3, x)) ** (1 / 3) for x in XS}, target=(1 / Z[3]) ** (1 / 3)),
        src="Bagnato, Pritchard & Kleppner 1987")

    # ---------------- superconductivity: zeta(3), gamma
    bcs = 12 / (7 * Z[3])
    add(id="bcs-jump", field="Superconductors", zeta="ζ(3)", route="euler", label="law",
        name="BCS specific-heat jump at the superconducting transition",
        formula="ΔC/(γT_c) = 12/(7ζ(3)) ≈ 1.426",
        why="When a metal turns superconducting its heat capacity jumps by a fixed factor. Expanding the BCS gap equation near T_c gives the sum Σ 1/(2n+1)³ = (7/8)ζ(3): the odd numbers only, which is ζ(3) with the prime 2 removed.",
        check=dict(what="Σ_{n≥0} 1/(2n+1)³ vs (7/8)ζ(3)", got=float(mp.nsum(lambda n: 1 / (2 * n + 1) ** 3, [0, mp.inf])), want=7 / 8 * Z[3]),
        value=bcs, unit="(dimensionless)",
        measured=dict(value=None, src="Weak-coupling metals (aluminium) come within a few percent; strong-coupling lead is near 2.7 (Carbotte 1990, Rev. Mod. Phys. 62, 1027)",
                      note="This is where the law breaks: the formula assumes weak electron–phonon coupling. Its failure measures how strongly a metal's electrons couple."),
        prime_series=dict(s=3, values={x: 12 / (7 * zp(3, x)) for x in XS}, target=bcs),
        src="Bardeen, Cooper & Schrieffer 1957")

    gap = math.pi * math.exp(-float(mp.euler))
    add(id="bcs-gap", field="Superconductors", zeta="γ (Euler)", route="mertens", label="law",
        name="BCS gap ratio",
        formula="Δ(0)/(kT_c) = π e^{−γ} ≈ 1.764",
        why="The energy gap at zero temperature in units of T_c. It contains Euler's γ, which the primes build through Mertens' third theorem ∏(1−1/p) ≈ e^{−γ}/ln x. A weaker, indirect prime link.",
        value=gap, unit="(dimensionless)",
        measured=dict(value=None, src="Tinkham, Introduction to Superconductivity, ch. 3",
                      note="Aluminium and tin are near the BCS value; lead and mercury are well above it (strong coupling)."),
        src="BCS 1957")

    gl = 7 * Z[3] / (8 * math.pi**2)
    add(id="gl-coefficient", field="Superconductors", zeta="ζ(3)", route="euler", label="law",
        name="Ginzburg–Landau coefficient from BCS (Gor'kov)",
        formula="β ∝ 7ζ(3)/(8π²(kT_c)²)",
        why="Gor'kov derived the Ginzburg–Landau theory of superconductors from BCS. The same odd-number sum gives the ζ(3) in its quartic term, which fixes the size of vortices and the critical fields.",
        value=gl, unit="(dimensionless factor)",
        prime_series=dict(s=3, values={x: 7 * zp(3, x) / (8 * math.pi**2) for x in XS}, target=gl),
        src="Gor'kov 1959")

    # ---------------- quantum vacuum: zeta(-3), zeta(3)
    zm3 = float(mp.zeta(-3))
    fe = float(2**-3 * mp.pi**-4 * mp.sin(-3 * mp.pi / 2) * mp.gamma(4) * mp.zeta(4))
    a = 1e-6
    P = math.pi**2 * hb * c / (240 * a**4)
    add(id="casimir", field="Quantum vacuum", zeta="ζ(−3) = 1/120", route="continuation", label="law",
        name="Casimir force between two metal plates",
        formula="E/A = −π²ħc/(720a³),  P = −π²ħc/(240a⁴)",
        why="Two uncharged mirrors attract, because the vacuum allows fewer light waves between them than outside. Summing the allowed waves gives the divergent 1³+2³+3³+…, which zeta regularisation replaces with ζ(−3) = 1/120. There is no Euler product at s = −3; the value comes from ζ(4) = ∏1/(1−p⁻⁴) through Riemann's functional equation. So the primes are in, but only through that door.",
        check=dict(what="ζ(−3) from the functional equation using ζ(4)", got=fe, want=zm3),
        value=P, unit="Pa at a = 1 µm (attractive)",
        measured=dict(value=None, src="Lamoreaux 1997, PRL 78, 5 (≈5%); Mohideen & Roy 1998, PRL 81, 4549 (≈1%); Bressi et al. 2002, PRL 88, 041804 (parallel plates, ≈15%)",
                      note="Real metals need corrections for finite conductivity, roughness and temperature (Lifshitz theory)."),
        prime_series=dict(s=4, values={x: math.pi**2 * hb * c / (240 * a**4) * (zp(4, x) / Z[4]) for x in XS}, target=P),
        src="Casimir 1948")

    add(id="casimir-thermal", field="Quantum vacuum", zeta="ζ(3)", route="euler", label="law",
        name="Casimir force at high temperature (classical limit)",
        formula="F/A = −ζ(3) kT/(8πa³)",
        why="At large separations heat, not the vacuum, dominates, and the force switches to a ζ(3) law that is independent of ħ.",
        value=Z[3] / (8 * math.pi), unit="(coefficient of kT/a³)",
        measured=dict(value=None, src="Sushkov et al. 2011, Nature Phys. 7, 230",
                      note="Thermal Casimir force observed; how to model the metal plates (Drude vs plasma) is still argued."),
        prime_series=dict(s=3, values={x: zp(3, x) / (8 * math.pi) for x in XS}, target=Z[3] / (8 * math.pi)),
        src="Lifshitz 1956; Schwinger, DeRaad & Milton 1978")

    # ---------------- QED and QCD: zeta(3), zeta(5)
    ln2 = math.log(2)
    A2 = 197 / 144 + math.pi**2 / 12 - math.pi**2 / 2 * ln2 + 0.75 * Z[3]
    a4 = float(mp.polylog(4, 0.5))
    A3 = (28259 / 5184 + 17101 / 810 * math.pi**2 - 298 / 9 * math.pi**2 * ln2 + 139 / 18 * Z[3]
          - 239 / 2160 * math.pi**4 + 83 / 72 * math.pi**2 * Z[3] - 215 / 24 * Z[5]
          + 100 / 3 * (a4 + ln2**4 / 24 - math.pi**2 * ln2**2 / 24))
    add(id="qed-ae-2loop", field="Particle physics", zeta="ζ(3)", route="euler", label="law",
        name="Electron magnetic moment, 2-loop term",
        formula="A₂ = 197/144 + π²/12 − (π²/2) ln 2 + (3/4) ζ(3)",
        why="The electron is a slightly stronger magnet than Dirac predicted. The second correction in quantum electrodynamics contains ζ(3), so the most precisely tested prediction in science contains a product over all primes.",
        check=dict(what="A₂ vs published −0.328478965579…", got=A2, want=-0.328478965579193, tol=1e-12),
        value=A2, unit="(coefficient of (α/π)²)",
        measured=dict(value=None, src="Fan et al. 2023, PRL 130, 071801 (aₑ to 0.11 ppb); the full series agrees with it (see the Constants page, figure c07)",
                      note="Consistency, not an independent proof: α itself is partly fitted from aₑ."),
        prime_series=dict(s=3, values={x: 197 / 144 + math.pi**2 / 12 - math.pi**2 / 2 * ln2 + 0.75 * zp(3, x) for x in XS}, target=A2),
        src="Petermann 1957; Sommerfield 1957")

    add(id="qed-ae-3loop", field="Particle physics", zeta="ζ(3), ζ(5)", route="euler", label="law",
        name="Electron magnetic moment, 3-loop term",
        formula="A₃ = … + 139/18 ζ(3) + 83/72 π²ζ(3) − 215/24 ζ(5) + 100/3 [Li₄(½) + …]",
        why="The third correction adds ζ(5) = ∏1/(1−p⁻⁵). Higher loops bring in more zeta values and their cousins (multiple zeta values).",
        check=dict(what="A₃ from the Laporta–Remiddi formula vs published 1.181241456…", got=A3, want=1.181241456587, tol=1e-11),
        value=A3, unit="(coefficient of (α/π)³)",
        src="Laporta & Remiddi 1996, Phys. Lett. B 379, 283")

    b3 = 149753 / 6 + 3564 * Z[3]
    add(id="qcd-beta3", field="Particle physics", zeta="ζ(3)", route="euler", label="theory",
        name="Four-loop running of the strong force (QCD β₃)",
        formula="β₃ = 149753/6 + 3564 ζ(3) − (1078361/162 + 6508/27 ζ(3)) n_f + …",
        why="How fast the strong force weakens at high energy. ζ(3) enters at four loops; the effect is used in every precise αs fit, but this single coefficient cannot be isolated by experiment.",
        check=dict(what="β₃(n_f = 0) vs published 29242.964", got=b3, want=29242.964, tol=2e-8),
        value=b3, unit="(n_f = 0, a = αs/4π normalisation)",
        prime_series=dict(s=3, values={x: 149753 / 6 + 3564 * zp(3, x) for x in XS}, target=b3),
        src="van Ritbergen, Vermaseren & Larin 1997, Phys. Lett. B 400, 379")

    # ---------------- lattice statistical mechanics: Catalan's constant (L-function)
    def dimers(Lsz):
        s = 0.0
        for j in range(1, Lsz // 2 + 1):
            for kk in range(1, Lsz // 2 + 1):
                s += math.log(4 * math.cos(math.pi * j / (Lsz + 1)) ** 2 + 4 * math.cos(math.pi * kk / (Lsz + 1)) ** 2)
        return s
    t8 = round(math.exp(dimers(8)))
    add(id="dimers", field="Lattice models", zeta="G = L(2, χ₄)", route="L", label="theorem",
        name="Domino tilings (dimers) on a square lattice",
        formula="(1/N) ln(#tilings) → G/π ≈ 0.2916,  G = ∏ 1/(1 − χ₄(p)p⁻²)",
        why="How many ways can dominoes cover a large board? The entropy per square is Catalan's constant over π, and Catalan's constant is an Euler product over primes, each prime weighted +1 or −1 by its remainder mod 4. Models adsorbed molecules on surfaces.",
        check=dict(what="Kasteleyn formula for an 8×8 board vs 12,988,816 tilings", got=float(t8), want=12988816.0),
        value=G / math.pi, unit="per lattice site",
        prime_series=dict(s="L4", values={x: math.exp(logs["L4"][x]) / math.pi for x in XS}, target=G / math.pi),
        src="Kasteleyn 1961; Temperley & Fisher 1961")

    # ---------------- theory with no test, models, analogies
    add(id="string-26", field="String theory", zeta="ζ(−1) = −1/12", route="continuation", label="theory",
        name="Critical dimension of the bosonic string",
        formula="(D−2)/2 · ζ(−1) = −1  ⇒  D = 26",
        why="Requiring the quantum string to respect relativity forces the zero-point sum 1+2+3+… to be replaced by ζ(−1) = −1/12, which fixes spacetime at 26 dimensions (10 for superstrings). Untested by experiment.",
        check=dict(what="ζ(−1)", got=float(mp.zeta(-1)), want=-1 / 12),
        value=26, unit="dimensions", src="Brower 1972; Goddard & Thorn 1972; Polchinski, String Theory vol. 1")

    add(id="primon-gas", field="Model systems", zeta="ζ(β)", route="euler", label="model",
        name="The primon (Riemann) gas",
        formula="Z(β) = Σ n^{−β} = ζ(β) = ∏_p 1/(1 − p^{−β})",
        why="Imagine a gas of bosons whose single-particle energies are ln 2, ln 3, ln 5, ln 7, …, one level per prime. Its partition function is exactly ζ(β), and Euler's product is just the gas factorising into independent modes. It explains why Euler products appear across thermal physics: every free Bose gas is a product over modes. The pole at β = 1 is a Hagedorn temperature.",
        check=dict(what="Z(2) from primes ≤ 10⁸ vs π²/6", got=math.exp(logs[2.0][10**8]), want=math.pi**2 / 6, tol=1e-8),
        value=Z[2], unit="Z at β = 2",
        prime_series=dict(s=2, values={x: zp(2, x) for x in XS}, target=Z[2]),
        src="Julia 1990; Spector 1990, Commun. Math. Phys. 127, 239")

    add(id="zeros-gue", field="Quantum chaos", zeta="zeros of ζ(s)", route="euler", label="analogy",
        name="Zeta zeros behave like energy levels of chaotic quantum systems",
        formula="pair correlation 1 − (sin πu/πu)² (Montgomery 1973)",
        why="The spacing of zeta's zeros matches the spacing of energy levels in heavy nuclei and chaotic quantum systems (random-matrix GUE statistics), and Gutzwiller's trace formula looks like Riemann's explicit formula with primes playing the role of periodic orbits. No physical system with the zeros as its energy levels is known (Hilbert–Pólya, Berry–Keating). Checked on this site: H5 on the Results page.",
        value=None, unit="", src="Montgomery 1973; Odlyzko 1987; Berry & Keating 1999")

    # ---------------- added 10 December 2026: nuclei, plasma, black holes
    If1 = q(lambda x: x / (mp.exp(x) + 1))
    add(id="nuclear-level-density", field="Nuclei", zeta="η(2) (twice: ζ(2))", route="euler-2", label="law",
        name="Level density of a hot nucleus (Bethe's Fermi-gas formula)",
        formula="E = a T²,  a = (π²/6) g,  ρ(E) ∝ exp(2√(aE))",
        why="A heated nucleus is a gas of protons and neutrons near their Fermi level. Adding up the excitations of particles and of holes gives 2 × ∫x/(eˣ+1)dx = 2η(2) = π²/6, so the number of quantum states grows as exp(2√(aE)) with a = (π²/6) × (single-particle levels per MeV).",
        check=dict(what="2 ∫₀^∞ x/(eˣ+1) dx vs ζ(2)", got=2 * If1, want=Z[2]),
        value=math.pi ** 2 / 6, unit="(coefficient of g in a)",
        measured=dict(value=None, src="Gilbert & Cameron 1965; Egidy & Bucurescu 2005 (fits to neutron-resonance spacings)",
                      note="Measured a is about A/8 per MeV; the plain Fermi-gas g gives about A/15, so the shape of the law holds but g needs an effective mass and surface terms."),
        prime_series=dict(s=2, values={x: zp(2, x) for x in XS}, target=Z[2]),
        src="Bethe 1936")
    I3f = q(lambda x: x ** 3 / (mp.exp(x) + 1))
    qgp = math.pi ** 2 / 90 * (16 + 7 / 8 * 36)
    add(id="qgp-sb", field="Plasma", zeta="ζ(4), η(4)", route="euler-2", label="law",
        name="Pressure of the quark–gluon plasma (Stefan–Boltzmann limit, 3 light quarks)",
        formula="p/T⁴ = (π²/90)(16 + (7/8)·36) = 5.21",
        why="Above about 155 MeV protons and neutrons melt into a plasma of quarks and gluons. If they moved freely, the pressure would be the blackbody sum over 16 gluon states and 36 quark states, the quarks counting 7/8 each: the same ζ(4) with the prime 2 changed for fermions.",
        check=dict(what="∫₀^∞ x³/(eˣ+1) dx vs (7/8)·6ζ(4)", got=I3f, want=7 / 8 * 6 * Z[4]),
        value=qgp, unit="(p/T⁴)",
        measured=dict(value=None, src="Borsányi et al. 2014, Phys. Lett. B 730, 99; HotQCD, Bazavov et al. 2014, Phys. Rev. D 90, 094503",
                      note="Lattice QCD reaches about three quarters of this limit at two to three times the transition temperature; the rest is interaction."),
        prime_series=dict(s=4, values={x: math.pi ** 2 / 90 * (16 + 7 / 8 * 36) * zp(4, x) / Z[4] for x in XS}, target=qgp),
        src="Stefan–Boltzmann counting; Collins & Perry 1975")
    haw = 27 * math.pi ** 3 / 60 / (8 * math.pi) ** 4
    add(id="hawking-power", field="Gravity", zeta="ζ(4)", route="euler", label="theory",
        name="Power radiated by a black hole as photons (Hawking, geometric-optics limit)",
        formula="P = σ T_H⁴ · 27πG²M²/c⁴ = 27/(245760π) · ħc⁶/(G²M²)",
        why="A black hole glows at the Hawking temperature T_H = ħc³/(8πGMk). Treating it as a blackbody of the size of its photon-capture area gives the Stefan–Boltzmann law, ζ(4) and all, and a power that grows as 1/M².",
        check=dict(what="(π²/60)·27π/(8π)⁴ vs 27/(245760π)", got=haw, want=27 / (245760 * math.pi)),
        value=haw, unit="(coefficient of ħc⁶/(G²M²))",
        measured=dict(value=None, src="Page 1976, Phys. Rev. D 13, 198 (exact greybody factors)",
                      note="Never observed: a solar-mass black hole is at 6 × 10⁻⁸ K, colder than the microwave background. The exact greybody calculation gives a somewhat lower photon power than this blackbody estimate."),
        prime_series=dict(s=4, values={x: haw * zp(4, x) / Z[4] for x in XS}, target=haw),
        src="Hawking 1974; Page 1976")
    return E


# ---------------------------------------------------------------- figures

ROUTE_COL = {"euler": CREAM, "euler-2": BLUE, "L": AQUA, "continuation": ORANGE, "mertens": MUTED, "none": RED}
LABEL_MARK = {"theorem": "o", "law": "s", "theory": "^", "model": "D", "analogy": "v"}


def fig_convergence(path, E):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(15, 7.5), dpi=100)
    picks = [("stefan-boltzmann", "Stefan–Boltzmann σ  [ζ(4)]", CREAM), ("photon-number", "CMB photons per cm³  [ζ(3)]", AQUA),
             ("lorenz-number", "Lorenz number L  [ζ(2)]", BLUE), ("bec-tc", "BEC temperature T_c  [ζ(3/2)]", ORANGE),
             ("dimers", "domino entropy G/π  [L(2,χ₄)]", "#b08ee6"), ("qed-ae-2loop", "electron g−2, A₂  [ζ(3)]", RED)]
    by = {e["id"]: e for e in E}
    for i, (eid, lab, col) in enumerate(picks):
        ps = by[eid]["prime_series"]
        xs = sorted(ps["values"])
        err = [max(abs(ps["values"][x] / ps["target"] - 1), 1e-16) for x in xs]
        ax.loglog(xs, err, "-o", color=col, lw=2.4, ms=6, label=lab)
    ax.axhline(1e-6, color=FAINT, lw=1)
    ax.axhspan(5e-17, 4e-16, color=FAINT, alpha=0.6, lw=0)
    ax.text(12, 2.2e-16, "limit of computer arithmetic (16 digits)", color=MUTED, fontsize=10.5, va="center")
    ax.text(12, 1.4e-6, "one part per million", color=MUTED, fontsize=11)
    ax.set_xlabel("using every prime up to x")
    ax.set_ylabel("relative error of the physical constant")
    ax.set_title("Physical constants rebuilt from the primes alone", pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=11.5)
    ax.text(1.02, 0.42, "Each line recomputes a law of physics\nwith its ζ value replaced by the\nproduct over primes ≤ x.\n\nSteeper = needs fewer primes.\n\nζ(3/2) (Bose–Einstein) is the slowest:\n100 million primes give only 5 digits.",
            transform=ax.transAxes, ha="left", va="top", fontsize=11.5, color=MUTED)
    fig.subplots_adjust(left=0.07, right=0.72, top=0.92, bottom=0.1)
    return _finish(fig, path)


def fig_map(path, E):
    plt = _plt()
    fields = []
    for e in E:
        if e["field"] not in fields:
            fields.append(e["field"])
    cols = ["ζ(−3)\nζ(−1)", "ζ(3/2)\nζ(5/2)", "ζ(2)\nη(2)", "ζ(3)", "ζ(4)", "ζ(5)", "L(2,χ₄)", "γ", "zeros", "none"]

    def colkeys(e):
        z = e["zeta"]
        ks = []
        if "−3" in z or "−1" in z: ks.append(0)
        if "3/2" in z or "5/2" in z: ks.append(1)
        if "(2)" in z: ks.append(2)
        if "ζ(3)" in z or "η(3)" in z or "ζ(4)/ζ(3)" in z: ks.append(3)
        if "(4)" in z and "−" not in z: ks.append(4)
        if "ζ(5)" in z: ks.append(5)
        if "χ₄" in z: ks.append(6)
        if "γ" in z: ks.append(7)
        if "zeros" in z: ks.append(8)
        if z == "none": ks.append(9)
        if "β" in z: ks.append(2)
        return ks
    fig, ax = plt.subplots(figsize=(15, 8.5), dpi=100)
    from collections import defaultdict
    cell = defaultdict(list)
    for e in E:
        for kx in colkeys(e):
            cell[(fields.index(e["field"]), kx)].append(e)
    for (fy, kx), es in cell.items():
        for j, e in enumerate(es):
            dx = (j - (len(es) - 1) / 2) * 0.22
            ax.scatter(kx + dx, fy, s=230, marker=LABEL_MARK[e["label"]], color=ROUTE_COL[e["route"]],
                       edgecolor=BG, lw=1.2, zorder=3)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=12)
    ax.set_yticks(range(len(fields))); ax.set_yticklabels(fields, fontsize=12.5)
    ax.set_xlim(-0.6, len(cols) - 0.4); ax.set_ylim(len(fields) - 0.5, -0.5)
    for y in range(len(fields)):
        ax.axhline(y, color=FAINT, lw=0.8, zorder=0)
    ax.set_title("Where prime-built numbers turn up in physics", pad=12)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], marker="o", ls="", color=ROUTE_COL[r], ms=11, label=t) for r, t in
          [("euler", "Euler product over all primes"), ("euler-2", "same, prime 2 changed (fermions)"),
           ("L", "L-function (primes ± by remainder mod 4)"), ("continuation", "only via functional equation"),
           ("mertens", "Euler's γ (Mertens)"), ("none", "control: no prime link")]]
    h2 = [Line2D([], [], marker=m, ls="", color=INK, ms=10, label=l) for l, m in LABEL_MARK.items()]
    lg = ax.legend(handles=h1, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=11, title="How the primes get in", title_fontsize=12)
    ax.add_artist(lg)
    ax.legend(handles=h2, loc="lower left", bbox_to_anchor=(1.0, 0.0), fontsize=11, title="Kind of statement", title_fontsize=12)
    fig.subplots_adjust(left=0.13, right=0.70, top=0.93, bottom=0.1)
    return _finish(fig, path)


def fig_two(path):
    """Bose vs Fermi: only the prime-2 factor differs."""
    plt = _plt()
    from .sieve import primes_between
    p = primes_between(2, 30).astype(float)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.3), dpi=100, gridspec_kw=dict(width_ratios=[1.4, 1]))
    ax = axs[0]
    s = 4
    fac = 1 / (1 - p ** -s)
    fer = fac.copy(); fer[0] = fac[0] * (1 - 2 ** (1 - s))
    xs = np.arange(len(p))
    ax.bar(xs - 0.2, fac - 1, 0.4, bottom=1, color=CREAM, label="bosons (photons): 1/(1 − p⁻⁴)")
    ax.bar(xs + 0.2, fer - 1, 0.4, bottom=1, color=BLUE, label="fermions (neutrinos, electrons)")
    ax.axhline(1, color=MUTED, lw=1)
    ax.set_ylim(0.9, 1.09)
    ax.set_xticks(xs); ax.set_xticklabels([str(int(v)) for v in p], fontsize=12)
    ax.set_xlabel("prime p"); ax.set_ylabel("factor for this prime in ζ(4)")
    ax.set_title("Bose vs Fermi gas: the same product over primes", pad=10)
    ax.legend(loc="upper right", fontsize=11.5)
    ax.annotate("only the prime 2 differs:\n16/15 becomes 16/15 × 7/8 = 14/15", xy=(0.2, fer[0]), xytext=(2.2, 0.945),
                color=BLUE, fontsize=12, arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.text(2.6, 1.025, "every other prime: identical bars", color=MUTED, fontsize=11.5)
    ax = axs[1]
    labs = ["energy\nη(4)/ζ(4)", "number\nη(3)/ζ(3)", "Lorenz\nη(2)/ζ(2)"]
    vals = [7 / 8, 3 / 4, 1 / 2]
    ax.bar(labs, vals, color=[BLUE, BLUE, BLUE], width=0.55)
    for i, (v, t) in enumerate(zip(vals, ["7/8 = 1 − 2⁻³", "3/4 = 1 − 2⁻²", "1/2 = 1 − 2⁻¹"])):
        ax.text(i, v + 0.02, t, ha="center", fontsize=12.5)
    ax.set_ylim(0, 1.05)
    ax.set_title("Fermion ÷ boson = a factor of the prime 2", pad=10)
    fig.tight_layout()
    return _finish(fig, path)


# ---------------------------------------------------------------- driver

def _clean(E):
    out = []
    for e in E:
        d = dict(e)
        if d["prime_series"]:
            ps = d["prime_series"]
            d["prime_series"] = dict(s=ps["s"], target=ps["target"],
                                     relerr={str(x): abs(v / ps["target"] - 1) for x, v in ps["values"].items()})
        if d["check"]:
            ch = d["check"]
            ch["relerr"] = abs(ch["got"] / ch["want"] - 1) if ch["want"] else abs(ch["got"])
            ch["pass"] = bool(ch["relerr"] < ch.get("tol", 1e-9))
        out.append(d)
    return out


def run(out="zetaphys"):
    t0 = time.perf_counter()
    os.makedirs(out, exist_ok=True)
    logs, nprimes = prime_logs(10**8)
    E = build(logs)
    figs = [fig_map(os.path.join(out, "z01_map.jpg"), E),
            fig_convergence(os.path.join(out, "z02_convergence.jpg"), E),
            fig_two(os.path.join(out, "z03_prime_two.jpg"))]
    C = _clean(E)
    checks = [e for e in C if e["check"]]
    summary = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), primes_upto=10**8,
                   primes_used=nprimes, entries=C, checks=len(checks), checks_passed=sum(e["check"]["pass"] for e in checks),
                   figures=[os.path.basename(f) for f in figs], seconds=round(time.perf_counter() - t0, 1))
    with open(os.path.join(out, "catalogue.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write(_markdown(summary))
    return summary


def _markdown(s):
    L = ["# K5: where the primes enter physics", "",
         f"Generated {s['generated']} in {s['seconds']} s. {len(s['entries'])} entries; "
         f"{s['checks_passed']}/{s['checks']} numerical checks pass (relative error < 1e-9, or within the rounding of a published value). "
         f"Prime products use all {s['primes_used']:,} primes ≤ 10^8.", "",
         "| Law | Field | Value from | Route | Kind | Check | rel. error | error with primes ≤ 10^8 |", "|---|---|---|---|---|---|---|---|"]
    for e in s["entries"]:
        ch, ps = e["check"], e["prime_series"]
        ce = f"{ch['relerr']:.1e}" if ch else "–"
        pe = f"{ps['relerr'][str(10**8)]:.1e}" if ps else "–"
        L.append(f"| {e['name']} | {e['field']} | {e['zeta']} | {e['route']} | {e['label']} | "
                 f"{ch['what'] if ch else '–'} | {ce} | {pe} |")
    return "\n".join(L) + "\n"
