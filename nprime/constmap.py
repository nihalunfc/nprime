"""Phase 6, K6: data for the interactive constants map.

``nprime constmap --results constants/results.json --out DIR`` writes
``map-data.json`` (every node and link, with student-level explanations and
the numbers measured by ``nprime constants``) and copies the browser viewer
(``web/constmap/map.js`` and ``map.css``) next to it.

Every link carries one of five types, kept strictly apart:

- ``P`` theorem, and the link runs through the primes (a product or sum over p)
- ``T`` theorem (proven identity, no primes needed)
- ``L`` law of physics or definition (tested by experiment)
- ``R`` condition: the constant's value depends on it (energy, temperature, distance)
- ``N`` numerology: a formula that matches by luck and fails the test

Positions are a hand-made layout (x to the right, y up), the same one as
figure c01, extended with the thermal and Casimir links.
"""
from __future__ import annotations

import json
import math
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(HERE), "web", "constmap")

# id, symbol, name, kind, (x, y), catalogue symbol (or None), blurb, primes
NODES = [
    ("PRIMES", "PRIMES", "The prime numbers", "hub", (7.6, 5.0), None,
     "2, 3, 5, 7, 11, 13, … Whole numbers bigger than 1 that only 1 and themselves divide. Every whole number is built from them in exactly one way, which is why they reach so many constants.",
     "This is the primes themselves. Every cream line leaving this circle is a theorem: multiply or add something over all the primes and you get that constant exactly."),
    ("pi", "π", "Pi", "math", (4.0, 8.9), "π",
     "The distance round any circle divided by its width: 3.14159… It never ends and never repeats.",
     "Yes. Multiply p²/(p² − 1) over every prime and you get π²/6. Primes of the form 4k+1 and 4k+3 together give π/4."),
    ("zeta2", "ζ(2)", "Zeta of 2 (Basel constant)", "math", (6.8, 9.6), "ζ(2)",
     "1 + 1/4 + 1/9 + 1/16 + … (one over every square number). Euler showed in 1734 that the total is exactly π²/6.",
     "Yes, by Euler's product (1737): the sum over all numbers equals a product over the primes only. It is also the chance that two random whole numbers share no prime factor: 6/π² ≈ 61%."),
    ("zeta3", "ζ(3)", "Apéry's constant", "math", (9.4, 9.0), "ζ(3)",
     "1 + 1/8 + 1/27 + 1/64 + … (one over every cube number) = 1.20206… Apéry proved in 1979 that it is not a fraction.",
     "Yes: the product of p³/(p³ − 1) over all primes. It is also the one prime-built constant that sits inside measured physics (the electron's magnetism and the light left over from the Big Bang)."),
    ("zeta4", "ζ(4)", "Zeta of 4", "math", (6.0, 11.6), None,
     "1 + 1/16 + 1/81 + … (one over every fourth power) = π⁴/90 = 1.08232…",
     "Yes: the product of p⁴/(p⁴ − 1) over all primes. Through π⁴/90 it fixes how much light a hot object gives off (Stefan–Boltzmann law)."),
    ("G", "G", "Catalan's constant", "math", (1.8, 7.6), "G",
     "1 − 1/9 + 1/25 − 1/49 + … = 0.91597… Nobody knows yet whether it is a fraction.",
     "Yes: a product over the primes where primes of the form 4k+1 and 4k+3 get opposite signs."),
    ("K", "K", "Landau–Ramanujan constant", "prime", (4.4, 6.4), "K",
     "Counts the numbers that are a sum of two squares (like 5 = 1 + 4): up to x there are about K·x/√(ln x) of them. K = 0.76422…",
     "Yes, defined by a product over primes of the form 4k+3 (Landau 1908)."),
    ("e", "e", "Euler's number", "math", (1.2, 5.0), "e",
     "The number behind all smooth growth: 2.71828… Money growing at 100% a year, compounded every instant, ends the year as e times the start.",
     "Yes. Multiply all primes up to x together and take the x-th root: the answer tends to e. This is the prime number theorem in disguise."),
    ("phi", "φ", "Golden ratio", "math", (2.0, 2.4), "φ",
     "(1 + √5)/2 = 1.61803… The ratio of neighbouring Fibonacci numbers (1, 1, 2, 3, 5, 8, 13, …) tends to it.",
     "Yes, through the Fibonacci numbers: every prime p except 2 and 5 divides the Fibonacci number F(p−1) or F(p+1) (Lucas's law)."),
    ("gamma", "γ", "Euler–Mascheroni constant", "math", (4.0, 0.9), "γ",
     "1 + 1/2 + 1/3 + … + 1/n grows like ln n plus a fixed gap. That gap is γ = 0.57722… Nobody knows whether it is a fraction.",
     "Yes: by Mertens's third theorem (1874), multiplying (1 − 1/p) over all primes up to x gives about e^−γ / ln x."),
    ("M", "M", "Meissel–Mertens constant", "prime", (6.2, 0.9), "M",
     "1/2 + 1/3 + 1/5 + 1/7 + … (one over every prime) grows like ln ln x plus a fixed gap. That gap is M = 0.26150…",
     "Defined by the primes (Mertens's second theorem)."),
    ("C2", "C₂", "Twin-prime constant", "prime", (8.4, 0.3), "C₂",
     "0.66016… It sets how many twin primes (pairs like 11 and 13) there should be, if the Hardy–Littlewood guess is right.",
     "Defined as a product over the odd primes. The count it predicts is a conjecture, but the constant itself is exact."),
    ("A", "A", "Artin's constant", "prime", (10.4, 1.0), "A",
     "0.37395… The share of primes p for which 2 (or another suitable number) cycles through every remainder mod p.",
     "Defined as a product over all primes. That the share really is A is proven only if the generalised Riemann hypothesis holds (Hooley 1967)."),
    ("B2", "B₂", "Brun's constant", "prime", (11.6, 2.6), "B₂",
     "Add 1/3 + 1/5 + 1/5 + 1/7 + 1/11 + 1/13 + … over every twin-prime pair. Brun proved in 1919 that the total is finite, about 1.90216.",
     "Defined by the twin primes. Only estimated: the sum converges far too slowly to compute exactly."),
    ("ln2", "ln 2", "Natural log of 2", "math", (11.6, 9.9), "ln 2",
     "1 − 1/2 + 1/3 − 1/4 + … = 0.69315… The power you raise e to, to get 2.",
     "Not through a prime product. It appears beside ζ(3) inside the electron's magnetism."),
    ("delta", "δ", "Feigenbaum's constant", "math", (0.4, 0.0), "δ",
     "4.66920… In chaos, a system that doubles its rhythm (2, 4, 8, … beats) does so faster and faster, and the ratio between steps tends to δ for almost every such system.",
     "No known link to the primes or to any other constant here."),
    ("sqrt2", "√2", "Square root of 2", "math", (0.6, 9.8), "√2",
     "1.41421… The diagonal of a square with side 1. The first number proved not to be a fraction (ancient Greece).",
     "No product over primes gives it. Its continued fraction is 1; 2, 2, 2, … (all prime), but that is a pattern of square roots, not of primes."),
    # physics
    ("ae", "aₑ", "Electron magnetic anomaly", "phys", (13.6, 8.6), "aₑ",
     "The electron is a tiny magnet, 0.116% stronger than the simplest theory says. That extra, aₑ = 0.00115965218046, is one of the most precisely measured numbers in science.",
     "Yes, indirectly: its theoretical formula contains ζ(3), a product over the primes, and theory matches measurement to a fifth of the uncertainty."),
    ("alpha", "α⁻¹", "Fine-structure constant (inverse)", "phys", (14.8, 6.0), "α⁻¹",
     "How strongly light and electrons interact. At everyday energies 1/α = 137.035999177. It has no units, so its digits mean something in any unit system.",
     "No formula in π or primes passes the test. It reaches ζ(3) only through aₑ. It also is not fixed: it grows stronger at higher energy."),
    ("mu", "μ", "Proton/electron mass ratio", "phys", (12.6, 4.2), "μ",
     "A proton is 1836.152673426 times heavier than an electron.",
     "No. The famous 6π⁵ is 1.1 million standard deviations off."),
    ("mmu", "mμ/mₑ", "Muon/electron mass ratio", "phys", (13.2, 2.0), "mμ/me",
     "The muon is a heavy cousin of the electron, 206.768 times heavier.",
     "No. No formula beats the random-number baseline."),
    ("mtau", "mτ/mₑ", "Tau/electron mass ratio", "phys", (20.2, 1.6), "mτ/me",
     "The tau is the heaviest cousin of the electron, 3477.23 times heavier.",
     "No. It takes part in the Koide formula, an unexplained match (see its link)."),
    ("sin2", "sin²θ", "Weak mixing angle", "phys", (17.0, 8.4), "sin²θ",
     "How the electromagnetic and weak forces are mixed into one electroweak force: 0.23122 at the Z boson's energy (91 GeV).",
     "No. It changes with energy, so a single exact formula for it cannot exist without saying which energy."),
    ("mwz", "mW/mZ", "W/Z mass ratio", "phys", (17.4, 10.0), "mW/mZ",
     "The W and Z bosons carry the weak force. Their mass ratio is 0.88145.",
     "No. It is tied to the mixing angle by the electroweak law, not to primes."),
    ("as", "αs", "Strong coupling", "phys", (16.0, 2.9), "αs",
     "How strongly quarks stick together: 0.118 at 91 GeV. It gets weaker at higher energy (asymptotic freedom, Nobel Prize 2004).",
     "No. It runs with energy."),
    ("aG", "αG", "Gravitational coupling", "phys", (15.4, 0.4), "αG",
     "Gravity's strength between two protons, on the same scale as α: 5.9 × 10⁻³⁹. Gravity is about 10³⁶ times weaker than electricity.",
     "No. It is set by the proton mass and Newton's G."),
    ("mnp", "mₙ/mₚ", "Neutron/proton mass ratio", "phys", (20.2, 3.4), "mn/mp",
     "The neutron is 1.00137841946 times heavier than the proton. That tiny extra mass is why hydrogen is stable and the neutron decays.",
     "No. Computed from quark masses and electromagnetism by lattice QCD (2015), not from any neat formula."),
    ("gp", "gₚ", "Proton g-factor", "phys", (20.2, 6.6), "gₚ",
     "The proton's magnetism in natural units: 5.5856946893.",
     "No formula beats the random baseline."),
    ("mhz", "mH/mZ", "Higgs/Z mass ratio", "phys", (20.2, 8.6), "mH/mZ",
     "The Higgs boson (found 2012) is 1.373 times heavier than the Z boson.",
     "No formula beats the random baseline."),
    ("sigma", "σ", "Stefan–Boltzmann constant", "phys", (10.4, 12.4), None,
     "How much light a hot object gives off: power per area = σT⁴. σ = 5.670374419 × 10⁻⁸ W m⁻² K⁻⁴ (exact in SI since 2019).",
     "Yes, through ζ(4): σ = (π²/60)·k⁴/(ħ³c²), and the π²/60 comes from π⁴/90 = ζ(4), a product over primes."),
    ("ngamma", "nγ", "Blackbody photon density", "phys", (13.0, 11.9), None,
     "How many particles of light fill a hot box: n = (2ζ(3)/π²)(kT/ħc)³. For the cosmic microwave background (2.7255 K) that is about 411 photons in every cubic centimetre of space.",
     "Yes, through ζ(3), the same prime product as in the electron's magnetism."),
    ("casimir", "Casimir", "Casimir effect", "phys", (3.0, 11.8), None,
     "Two uncharged metal plates in a vacuum pull together, pushed by the vacuum's own quantum fluctuations. Pressure = π²ħc/(240 d⁴). Measured to about 1% (Mohideen 1998).",
     "Through ζ: the 240 comes from ζ(−3) = 1/120, which the functional equation ties to ζ(4) = π⁴/90. The primes enter only through that continuation."),
    # from the zeta-in-physics catalogue (track K5, /n-prime/zeta-physics/)
    ("zeta32", "ζ(3/2)", "Zeta of 3/2", "math", (8.4, 12.9), None,
     "1 + 1/2^1.5 + 1/3^1.5 + … = 2.61238… Zeta at a fraction: it still has an Euler product, because 3/2 is bigger than 1.",
     "Yes: the product of 1/(1 − p^(−3/2)) over all primes. It sets when a gas of atoms becomes a Bose–Einstein condensate."),
    ("bec", "BEC", "Bose–Einstein condensation", "phys", (10.6, 14.7), None,
     "Cool a gas of certain atoms below a critical temperature and a large share of them fall into the same lowest state, acting as one giant wave (first made in 1995, Nobel Prize 2001). In a box, the critical temperature is Tc = (2πħ²/mk)·(n/ζ(3/2))^(2/3).",
     "Yes, through ζ(3/2); in the harmonic traps used in real experiments, through ζ(3)."),
    ("debye", "Debye", "Heat capacity of crystals", "phys", (7.6, 14.9), None,
     "At low temperature a crystal stores heat in sound waves. Debye's law (1912): heat capacity ∝ (12π⁴/5)(T/Θ)³. The π⁴ is the same ζ(4) = π⁴/90 as in glowing hot objects.",
     "Yes, through ζ(4)."),
    ("lorenz", "Lorenz", "Wiedemann–Franz law", "phys", (2.0, 14.6), None,
     "Good conductors of electricity are good conductors of heat, and the ratio is fixed: L = (π²/3)(k/e)² = 2.44 × 10⁻⁸ W Ω K⁻². Electrons are fermions, so the sum is η(2) = ζ(2)/2.",
     "Yes, through ζ(2) with only the prime 2's factor changed (fermions)."),
    ("g0", "g₀", "Quantum of thermal conductance", "phys", (4.8, 14.9), None,
     "The most heat one channel can carry: g₀ = π²k²T/(3h). Measured in nanowires (Schwab 2000).",
     "Yes, through ζ(2) = π²/6."),
    ("bcs", "BCS", "Superconductors (BCS theory)", "phys", (13.4, 14.4), None,
     "Below a critical temperature some metals lose all electrical resistance. BCS theory (1957) predicts that the heat capacity jumps at that point by ΔC/C = 12/(7ζ(3)) = 1.43, as measured in aluminium and tin. Its gap ratio is π·e^−γ = 1.76.",
     "Yes, through ζ(3) (and γ, which Mertens ties to the primes)."),
    ("dimers", "Domino", "Domino tilings", "math", (-0.9, 6.2), None,
     "How many ways can dominoes cover a big chessboard? Kasteleyn (1961): about e^(G·N/π) for N squares, where G is Catalan's constant. The same count is the entropy of a physical dimer model.",
     "Yes, through Catalan's G, an L-function product over primes 4k+1 and 4k+3."),
    # rest of the zeta-in-physics catalogue (K5), added 10 Dec 2026
    ("zeta5", "ζ(5)", "Zeta of 5", "math", (10.4, 16.6), None,
     "1 + 1/2⁵ + 1/3⁵ + … = 1.0369277… Like ζ(3), no simple formula in π is known.",
     "Yes: the product of 1/(1 − p⁻⁵) over all primes. It enters the electron's magnetism at three loops."),
    ("sommerfeld", "C_el", "Heat capacity of metals", "phys", (1.2, 16.4), None,
     "Electrons in a metal store heat in proportion to temperature: C = (π²/3)k²g(E_F)T (Sommerfeld 1928). Same Fermi integral as the Lorenz number.",
     "Yes, through ζ(2) with the prime 2's factor changed (fermions)."),
    ("neff", "7/8", "Why fermions count 7/8", "phys", (14.8, 16.8), None,
     "In a hot gas, each kind of fermion carries 7/8 of the energy of a boson and 3/4 of the number. This sets N_eff, the count of neutrino species seen in the cosmic microwave background (3.044 predicted, 2.99 ± 0.17 measured by Planck).",
     "Yes: 7/8 = 1 − 2⁻³ is the Euler product of ζ(4) with only the factor for the prime 2 changed."),
    ("sgamma", "s/n", "Entropy per photon", "phys", (12.6, 17.2), None,
     "Each photon of blackbody light carries entropy s/n = 2π⁴/(45ζ(3)) ≈ 3.602 k, and mean energy 2.701 kT. Used to turn the measured baryon-to-photon ratio into the amount of ordinary matter in the universe.",
     "Yes: a ratio of two Euler products, ζ(4)/ζ(3)."),
    ("string", "D = 26", "Dimension of the bosonic string", "phys", (-0.8, 9.0), None,
     "Quantum strings respect relativity only in 26 dimensions (10 for superstrings): the zero-point sum 1 + 2 + 3 + … is replaced by ζ(−1) = −1/12. Not tested by experiment.",
     "Through ζ(−1), tied to ζ(2) by Riemann's functional equation."),
    ("primon", "Primon gas", "The primon (Riemann) gas", "phys", (4.4, 2.0), None,
     "A model gas with one energy level per prime, at ln 2, ln 3, ln 5, … Its partition function is exactly ζ(β). A thought experiment, not a real material.",
     "It is the primes: Euler's product is the gas splitting into independent prime levels."),
    ("zeros", "Zeros", "Zeta zeros as energy levels", "math", (6.8, 1.0), None,
     "The spacing between zeros of ζ(s) matches the spacing of energy levels in heavy nuclei and chaotic quantum systems (Montgomery 1973, Dyson; Odlyzko's computations).",
     "Yes: Riemann's explicit formula turns the zeros into the primes and back."),
    ("wien", "Wien", "Wien's peak (control)", "phys", (17.6, 13.6), None,
     "The colour where a hot object shines brightest: hν = 2.821 kT. It solves x = 3(1 − e⁻ˣ), whose answer uses Lambert's W function.",
     "No: shown as a control. Not every blackbody number has a prime inside."),
    # conditions
    ("energy", "Energy", "Collision energy", "cond", (17.4, 5.0), None,
     "Higher energy means looking at shorter distances. Several 'constants' change value as you do.",
     "Not a constant: a condition. Use the Conditions panel to change it."),
    ("temp", "Temperature", "Temperature", "cond", (16.0, 12.6), None,
     "How hot something is. Blackbody light depends on it, while the constants σ and 2ζ(3)/π² stay fixed.",
     "Not a constant: a condition. Use the Conditions panel to change it."),
    ("gravity", "Gravity", "Newton's G", "cond", (17.8, 0.4), None,
     "Newton's gravitational constant G = 6.67430 × 10⁻¹¹ m³ kg⁻¹ s⁻². It has units, so on its own its digits mean nothing.",
     "No link to the primes."),
    ("plates", "Distance", "Gap between plates", "cond", (0.6, 12.6), None,
     "The Casimir pull depends on the gap d between the plates: halve the gap and the pressure grows 16 times.",
     "Not a constant: a condition. Use the Conditions panel to change it."),
]

# a, b, type, short label, explanation, evidence key
EDGES = [
    ("PRIMES", "zeta2", "P", "Euler product", "Multiply p²/(p² − 1) over every prime: 4/3 · 9/8 · 25/24 · … The answer is exactly ζ(2) (Euler 1737). Unique prime factorisation is what makes the product equal the sum.", "prod:zeta2"),
    ("zeta2", "pi", "T", "ζ(2) = π²/6", "Euler solved the Basel problem in 1734: 1 + 1/4 + 1/9 + … = π²/6. So the primes build π². This also means two random whole numbers share no prime factor with chance 6/π².", "squarefree"),
    ("PRIMES", "zeta3", "P", "Euler product", "Multiply p³/(p³ − 1) over every prime: the answer is ζ(3) = 1.2020569…", "prod:zeta3"),
    ("PRIMES", "zeta4", "P", "Euler product", "Multiply p⁴/(p⁴ − 1) over every prime: the answer is ζ(4). Same theorem as ζ(2) and ζ(3).", None),
    ("zeta4", "pi", "T", "ζ(4) = π⁴/90", "Euler again: every even zeta value is a fraction times a power of π. ζ(4) = π⁴/90, ζ(6) = π⁶/945. No such formula is known for ζ(3).", None),
    ("PRIMES", "G", "P", "L(2, χ₄)", "Multiply 1/(1 − 1/p²) for primes 4k+1 and 1/(1 + 1/p²) for primes 4k+3: the answer is Catalan's G.", "prod:catalan"),
    ("PRIMES", "pi", "P", "∏ → π/4", "Multiply p/(p − 1) for primes 4k+1 and p/(p + 1) for primes 4k+3, in order: the answer creeps towards π/4. It wobbles, because the two kinds of prime take turns leading.", "prod:L1chi4"),
    ("G", "pi", "T", "same L-function", "π/4 and G are the same function at two points: L(1, χ₄) = 1 − 1/3 + 1/5 − … = π/4 (Leibniz), and L(2, χ₄) = 1 − 1/9 + 1/25 − … = G.", None),
    ("PRIMES", "e", "P", "primorial → e", "Multiply all primes up to x (2·3·5·7 = 210 for x = 7) and take the x-th root. By the prime number theorem (1896) the answer tends to e. Slow: still 1 part in 10,000 off at 100 million.", "prod:theta"),
    ("PRIMES", "gamma", "P", "Mertens: e^−γ", "Multiply (1 − 1/p) over primes up to x, then times ln x: the answer tends to e^−γ = 0.56146… (Mertens's third theorem, 1874).", "prod:mertens3"),
    ("PRIMES", "M", "P", "Σ 1/p", "Add one over every prime up to x and subtract ln ln x: the answer tends to M (Mertens's second theorem).", "prod:recip"),
    ("M", "gamma", "T", "M = γ + Σ…", "M = γ + Σ over primes of [ln(1 − 1/p) + 1/p]. So M and γ differ by a sum over primes.", None),
    ("PRIMES", "C2", "P", "twin primes", "C₂ = product over odd primes of (1 − 1/(p − 1)²). It sets the expected number of twin primes up to x: about 2C₂·x/(ln x)².", "prod:twin"),
    ("PRIMES", "A", "P", "primitive roots", "A = product over all primes of (1 − 1/(p(p − 1))).", "prod:artin"),
    ("PRIMES", "K", "P", "a² + b²", "A prime is a sum of two squares exactly when it is 2 or of the form 4k+1 (Fermat, proved by Euler). K = (1/√2)·∏ over primes 4k+3 of (1 − 1/p²)^−½ counts such numbers.", "prod:lr"),
    ("K", "pi", "T", "∏ odd p = π²/8", "The product of 1/(1 − 1/p²) over all odd primes is π²/8 (from ζ(2)). K uses the 4k+3 half of that product, so it is tied to π.", None),
    ("PRIMES", "B2", "P", "Σ 1/twins", "Brun's constant is the sum of 1/p + 1/(p+2) over every twin-prime pair. Finite (Brun 1919), but known only to about 9 digits.", None),
    ("PRIMES", "phi", "P", "p | F(p ± 1)", "Every prime p other than 2 and 5 divides the Fibonacci number F(p − 1) or F(p + 1), and F(n) = (φⁿ − (−φ)⁻ⁿ)/√5. Checked here for all 2,260 primes below 20,000: no exceptions.", "fib"),
    ("pi", "e", "T", "e^iπ = −1", "Euler's identity. It joins e and π through the square root of −1, not through the primes.", None),
    ("phi", "pi", "T", "φ = 2 cos(π/5)", "The golden ratio is the diagonal of a regular pentagon with side 1, so φ = 2 cos(36°) = 2 cos(π/5).", None),
    ("gamma", "zeta2", "T", "γ = Σ(−1)ᵏζ(k)/k", "γ = ζ(2)/2 − ζ(3)/3 + ζ(4)/4 − … (Euler). Every zeta value is a prime product, so γ is built from them twice over.", None),
    # physics
    ("zeta3", "ae", "L", "2-loop QED", "The electron's anomaly is a series in α/π. The second term's coefficient is 197/144 + π²/12 − (π²/2)·ln 2 + (3/4)·ζ(3) = −0.328478965… (Petermann; Sommerfield 1957). So a product over the primes sits inside a measured number.", "qed"),
    ("ln2", "ae", "L", "2-loop QED", "ln 2 appears in the same two-loop coefficient as ζ(3).", "qed"),
    ("pi", "ae", "L", "α/2π + …", "Schwinger's first term (1948) is α/(2π). π appears in every term.", "qed"),
    ("alpha", "ae", "L", "aₑ = α/2π + …", "Quantum electrodynamics predicts aₑ from α. The sum of 5 loops plus small extras gives 0.00115965218050; measurement 0.00115965218046. Caution: the best α is partly taken from aₑ, so this is a consistency check.", "qed"),
    ("sin2", "mwz", "L", "mW/mZ = cos θ", "Electroweak theory: the W and Z masses differ because of the mixing angle, mW/mZ = cos θ in the on-shell scheme. (The 0.23122 shown is the MS-bar value, a slightly different definition, so cos θ from it is 0.8769 not 0.8815.)", None),
    ("energy", "alpha", "R", "137 → 128", "Charge is screened by pairs of virtual particles. Look closer (higher energy) and you see more of it: 1/α falls from 137.036 at low energy to about 128 at 91 GeV. Try the Energy slider.", "run:alpha"),
    ("energy", "as", "R", "asymptotic freedom", "The strong force gets weaker at high energy and stronger at low energy, so quarks are free inside a proton but can never be pulled out. Try the Energy slider.", "run:as"),
    ("energy", "sin2", "R", "runs", "The mixing angle depends on the energy at which it is measured. Try the Energy slider.", "run:sin2"),
    ("energy", "aG", "R", "(E/E_Planck)²", "Gravity couples to energy, so its strength between two particles of energy E is (E/E_Planck)². It becomes as strong as the other forces near 10¹⁹ GeV, the Planck energy. Try the Energy slider.", "run:aG"),
    ("gravity", "aG", "L", "G·mₚ²/ħc", "αG = G·mₚ²/(ħc): Newton's G made unit-free using the proton's mass.", None),
    ("mu", "aG", "L", "uses mₚ", "αG uses the proton mass, which is μ times the electron's.", None),
    ("zeta4", "sigma", "L", "σ = π²k⁴/60ħ³c²", "Planck's law (1900) adds up the light at every colour: ∫x³/(eˣ − 1)dx = 6·ζ(4) = π⁴/15. That integral sets σ. So the primes enter the radiation of every hot object.", "thermal"),
    ("zeta3", "ngamma", "L", "∫x²/(eˣ−1) = 2ζ(3)", "Counting photons instead of energy gives ∫x²/(eˣ − 1)dx = 2·ζ(3). So n = (2ζ(3)/π²)(kT/ħc)³: ζ(3) fixes how many photons fill the universe.", "thermal"),
    ("temp", "sigma", "R", "power ∝ T⁴", "Double the temperature and the light given off grows 16 times. σ stays the same: the temperature is the condition. Try the Temperature slider.", "thermal"),
    ("temp", "ngamma", "R", "n ∝ T³", "Double the temperature and there are 8 times as many photons. Try the Temperature slider.", "thermal"),
    ("zeta4", "casimir", "L", "ζ(−3) = 1/120", "Adding up the vacuum's allowed waves between plates gives the 'sum' 1³ + 2³ + 3³ + …, which means nothing as written. The zeta function's continuation gives it the value ζ(−3) = 1/120, tied to ζ(4) = π⁴/90 by Riemann's functional equation. That gives π²/240, and experiments agree.", "casimir"),
    ("plates", "casimir", "R", "P ∝ 1/d⁴", "The pressure grows as one over the gap to the fourth power. Try the Distance slider.", "casimir"),
    # zeta-in-physics catalogue (K5)
    ("PRIMES", "zeta32", "P", "Euler product", "Multiply 1/(1 − p^(−3/2)) over all primes: the answer is ζ(3/2). Euler's product works for any power bigger than 1, not just whole numbers.", None),
    ("zeta32", "bec", "L", "Tc ∝ (n/ζ(3/2))^⅔", "Counting how many atoms fit in the excited states of a gas gives a Bose integral equal to ζ(3/2). When the atoms outnumber that, the rest must condense. Confirmed in rubidium and sodium gases (1995).", None),
    ("zeta4", "debye", "L", "C ∝ (12π⁴/5)(T/Θ)³", "Debye's model of a crystal uses the same Bose integral as blackbody light, ∫x³/(eˣ − 1) = π⁴/15, so ζ(4) sets the low-temperature heat capacity of every insulating crystal.", None),
    ("zeta2", "lorenz", "L", "L = (π²/3)(k/e)²", "Electrons obey the Fermi integral ∫x²eˣ/(eˣ + 1)² = π²/3, which is 4·η(2) = 2·ζ(2). Only the factor from the prime 2 changes between bosons and fermions.", None),
    ("zeta2", "g0", "L", "g₀ = π²k²T/3h", "Heat carried by one channel: ∫x/(eˣ − 1)dx = ζ(2) = π²/6, which gives g₀ = π²k²T/(3h).", None),
    ("zeta3", "bcs", "L", "ΔC/C = 12/(7ζ(3))", "BCS theory's sums over electron frequencies give 7ζ(3)/8 (the odd-number part of ζ(3)), so the heat-capacity jump is 12/(7ζ(3)) = 1.426. Measured in weak-coupling superconductors such as aluminium: 1.4 to 1.5.", None),
    ("G", "dimers", "T", "e^(GN/π)", "Kasteleyn and Temperley–Fisher (1961): the number of domino tilings of a large board grows as e^(G·N/π). A theorem, used as the entropy of dimer models in physics.", None),
    ("zeta3", "as", "L", "4-loop running", "How fast the strong force changes with energy has a series of coefficients; the fourth (β₃, 1997) contains ζ(3). So ζ(3) shapes how αs runs, though not its value at 91 GeV.", None),
    # rest of the K5 catalogue
    ("PRIMES", "zeta5", "P", "Euler product", "Multiply 1/(1 − p⁻⁵) over every prime: the answer is ζ(5).", None),
    ("zeta5", "ae", "L", "3-loop QED", "The third term of the electron's anomaly contains ζ(3) and ζ(5) (Laporta and Remiddi 1996). More loops bring more zeta values.", None),
    ("zeta2", "sommerfeld", "L", "C = (π²/3)k²gT", "The Fermi integral ∫x²eˣ/(eˣ + 1)² = π²/3 = 2ζ(2): the linear heat capacity of every metal at low temperature.", None),
    ("zeta4", "neff", "L", "7/8 = 1 − 2⁻³", "Swap the Bose sum for the Fermi sum and the Euler product of ζ(4) survives except the factor for the prime 2: η(4)/ζ(4) = 7/8.", None),
    ("zeta4", "sgamma", "L", "s/n = 2π⁴/45ζ(3)", "Entropy over number of photons: two Bose integrals, so the ratio of ζ(4) to ζ(3).", None),
    ("zeta3", "sgamma", "L", "÷ ζ(3)", "The photon count in the denominator is the ζ(3) integral.", None),
    ("zeta3", "bec", "L", "traps: N = ζ(3)(kT/ħω)³", "In the harmonic traps of real experiments the density of states changes and ζ(3) replaces ζ(3/2): T_c = 0.94 ħω N^⅓/k (measured to a few percent).", None),
    ("gamma", "bcs", "L", "Δ/kT_c = πe^−γ", "BCS gap ratio 1.764: Euler's γ, which Mertens ties to the primes, sets the gap of weak-coupling superconductors (aluminium, tin).", None),
    ("zeta3", "casimir", "L", "hot plates: ζ(3)kT/8πa³", "At large gaps heat dominates and the Casimir force switches to a ζ(3) law with no ħ in it (observed by Sushkov and others, 2011).", None),
    ("zeta2", "string", "T", "ζ(−1) = −1/12", "Riemann's functional equation ties ζ(−1) = −1/12 to ζ(2) = π²/6. String theory uses it to replace 1 + 2 + 3 + …, which fixes D = 26.", None),
    ("PRIMES", "primon", "P", "Z(β) = ζ(β)", "One level per prime, at energy ln p: the partition function is Σ n^−β = ∏ 1/(1 − p^−β) = ζ(β).", None),
    ("PRIMES", "zeros", "P", "explicit formula", "Riemann's explicit formula writes the prime count as a sum over the zeros of ζ(s). The zeros' spacings follow random-matrix (GUE) statistics.", None),
    ("temp", "wien", "R", "hν = 2.821 kT", "The peak colour moves with temperature (Wien's law). The constant 2.821 comes from Lambert's W, not from zeta: a control.", None),
    # numerology
    ("mu", "pi", "N", "6π⁵ (Lenz)", "Lenz noticed in 1951 that 6π⁵ = 1836.118 is close to μ = 1836.153. Measurement is now so precise that the formula is 1.1 million standard deviations off.", "famous:μ"),
    ("alpha", "pi", "N", "4π³+π²+π", "Popular online formula and Wyler's 1969 formula both look close to 137.036, and both are thousands of standard deviations off. Random numbers near 137 get fits this close about as often.", "famous:α⁻¹"),
    ("mmu", "alpha", "N", "3/(2α)", "Nambu-style estimate mμ/mₑ ≈ 3/(2α) = 205.55, but the measured 206.768 is off by 0.6%, 260,000 standard deviations.", "famous:mμ/me"),
    ("mmu", "mtau", "N", "Koide 2/3", "Koide's 1981 formula: (mₑ + mμ + mτ)/(√mₑ + √mμ + √mτ)² = 2/3. Unlike the others it still fits within the measurement error. It is unexplained, it was found by searching, and the search test on this page did not include it, so it is shown as numerology until a theory predicts it.", "koide"),
]

TYPES = {
    "P": "Theorem through the primes",
    "T": "Theorem (no primes needed)",
    "L": "Law of physics or definition",
    "R": "Condition: value depends on it",
    "N": "Numerology: matches by luck",
}
# nodes that have an entry in the zeta-in-physics catalogue (K5)
ZETA_PHYSICS = {"sigma": "stefan-boltzmann", "ngamma": "photon-number", "casimir": "casimir", "ae": "qed-ae-2loop",
                "bec": "bec-tc", "debye": "debye-t3", "lorenz": "lorenz-number", "g0": "thermal-conductance-quantum",
                "bcs": "bcs-jump", "dimers": "dimers", "as": "qcd-beta3",
                "zeta5": "qed-ae-3loop", "sommerfeld": "sommerfeld", "neff": "fermion-7-8", "sgamma": "entropy-per-photon",
                "string": "string-26", "primon": "primon-gas", "zeros": "zeros-gue", "wien": "wien-peak"}
KINDS = {"hub": "The primes", "math": "Mathematical constant", "prime": "Constant defined by primes",
         "phys": "Measured physical constant", "cond": "Condition"}


def _koide(cat):
    a = cat["mμ/me"]["value"]
    b, ub = cat["mτ/me"]["value"], cat["mτ/me"]["unc"]
    q = lambda t: (1 + a + t) / (1 + math.sqrt(a) + math.sqrt(t)) ** 2
    Q = q(b)
    dQ = abs(q(b + ub) - q(b - ub)) / 2
    return dict(value=Q, target=2 / 3, unc=dQ, sigma=abs(Q - 2 / 3) / dQ)


def _thermal():
    from scipy import constants as sc
    z3 = 1.2020569031595942
    T = 2.7255
    n = 2 * z3 / math.pi ** 2 * (sc.k * T / (sc.hbar * sc.c)) ** 3
    sigma = math.pi ** 2 * sc.k ** 4 / (60 * sc.hbar ** 3 * sc.c ** 2)
    return dict(sigma=sigma, sigma_si=sc.Stefan_Boltzmann, k=sc.k, hbar=sc.hbar, c=sc.c, G=sc.G,
                cmb_T=T, cmb_n_per_cm3=n / 1e6, coef_n=2 * z3 / math.pi ** 2, zeta4=math.pi ** 4 / 90,
                planck_GeV=math.sqrt(sc.hbar * sc.c / sc.G) * sc.c ** 2 / sc.e / 1e9)


def build(results):
    cat = {c["sym"]: c for c in results["catalogue"]}
    prods = {p["key"]: p for p in results["prime_products"]}
    search = {}
    for r in results["search"]:
        search.setdefault(r["target"], []).append(
            {k: r[k] for k in ("alphabet", "size", "best", "relerr", "n_within_unc", "p", "p_holm")})
    cf = {r["const"]: r for r in results["cf"]["rows"]}
    dg = {r["const"]: r for r in results["digits"]["rows"]}
    famous = {}
    for f in results["famous"]:
        famous.setdefault(f["target"], []).append(f)
    th = _thermal()
    nodes = []
    for nid, sym, name, kind, (x, y), csym, blurb, primes in NODES:
        n = dict(id=nid, sym=sym, name=name, kind=kind, x=x, y=y, blurb=blurb, primes=primes)
        c = cat.get(csym) if csym else None
        if c:
            n.update(value=c["value"], unc=c["unc"], source=c["source"], note=c["note"])
            if csym in search:
                n["search"] = search[csym]
            if csym in cf:
                n["cf"] = {k: cf[csym][k] for k in ("n", "prime_share", "z", "head")}
            if csym in dg:
                n["digits"] = {k: dg[csym][k] for k in ("prefixes_tested", "prime_prefix_lengths", "count")}
        if nid in ZETA_PHYSICS:
            n["more"] = "/n-prime/zeta-physics/#" + ZETA_PHYSICS[nid]
        if nid == "zeta32":
            n.update(value=2.612375348685488, unc=0.0, source="mpmath")
        if nid == "zeta4":
            n.update(value=th["zeta4"], unc=0.0, source="exact: π⁴/90")
        if nid == "sigma":
            n.update(value=th["sigma_si"], unc=0.0, source="SI 2019 (exact); scipy.constants", unit="W m⁻² K⁻⁴")
        if nid == "ngamma":
            n.update(value=th["cmb_n_per_cm3"], unc=0.0, source="computed for T = 2.7255 K (CMB)", unit="photons per cm³")
        if nid == "gravity":
            n.update(value=th["G"], unc=1.5e-15, source="CODATA 2022", unit="m³ kg⁻¹ s⁻²")
        nodes.append(n)
    ids = {n["id"] for n in nodes}
    edges = []
    for a, b, t, lab, text, ev in EDGES:
        assert a in ids and b in ids, (a, b)
        e = dict(a=a, b=b, type=t, label=lab, text=text)
        if ev and ev.startswith("prod:"):
            p = prods[ev[5:]]
            e["product"] = {k: p[k] for k in ("expr", "target", "theorem", "value", "xs", "relerr")}
        elif ev == "squarefree":
            e["squarefree"] = results["squarefree"]
        elif ev == "fib":
            e["fibonacci"] = results["fibonacci"]
        elif ev == "qed":
            e["qed"] = dict(results["qed"], measured=cat["aₑ"]["value"], unc=cat["aₑ"]["unc"])
        elif ev and ev.startswith("famous:"):
            e["claims"] = famous[ev[7:]]
        elif ev == "koide":
            e["koide"] = _koide(cat)
        elif ev and ev.startswith("run:"):
            e["run"] = ev[4:]
        elif ev in ("thermal", "casimir"):
            e["cond"] = ev
        edges.append(e)
    phys = [r for r in results["search"] if r["kind"] == "phys"]
    return dict(
        generated=results["generated"], primes_upto=results["primes_upto"],
        types=TYPES, kinds=KINDS, nodes=nodes, edges=edges,
        constants=dict(thermal=th, mZ=91.1880, a_em_mZ=1 / 127.951, s2_mZ=0.23122, as_mZ=0.1180,
                       alpha0_inv=cat["α⁻¹"]["value"], mp_GeV=0.93827208943,
                       running=results["running"]),
        search_summary=dict(tests=results["tests"], phys_tests=len(phys),
                            phys_raw_p05=sum(r["p"] < 0.05 for r in phys),
                            significant=sorted({r["target"] for r in results["significant"]})),
    )


def run(results_path, out):
    with open(results_path, encoding="utf-8") as f:
        results = json.load(f)
    data = build(results)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "map-data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    for fn in ("map.js", "map.css"):
        shutil.copy(os.path.join(WEB, fn), os.path.join(out, fn))
    return data
