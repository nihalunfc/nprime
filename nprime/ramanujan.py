"""Phase 7: Ramanujan's open ends and mathematics without a known use.

nihal asked (2026-12-07) for a full sweep of Ramanujan's work that was left
unproven, incomplete or unexplained, with the status of each item, and of
pure-mathematical structures (exotic spheres and similar) that exist with no
known real-world use, asking whether any could have physical or prime meaning.

This module holds both catalogues as data and runs a numerical check for every
item where a computer can say something. A check never proves a theorem; it
can confirm a claim on a range, find a counterexample, or show how fast an
approximation converges. Every item carries one status label:

* ``proven``       : a published proof is accepted;
* ``proven-cond``  : proven only if RH or GRH holds;
* ``open``         : nobody has a proof or a counterexample;
* ``false``        : Ramanujan's statement is wrong as he wrote it;
* ``vague``        : the statement is too loose to be true or false;

and an ``explained`` field: whether mathematicians know *why* it holds (a
structure behind it), not only *that* it holds.

``nprime ramanujan --out DIR`` writes catalogue.json, results.md and figures
r01..r10 (web JPG, watermarked, gallery palette). About 3 minutes; ``--quick``
uses small ranges for CI.
"""
from __future__ import annotations

import json
import math
import os
import time
from fractions import Fraction

import numpy as np
from numba import njit

from .explained import _plt, _finish, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED

# ====================================================================== data
# Part A: Ramanujan. refs are short citations; urls where we checked online.
RAMANUJAN = [
    dict(id="R01", area="partitions", title="Partition congruences mod 5, 7, 11",
         source="Paper 1919; unpublished manuscript (1921 Watson notes)",
         claim="p(5n+4) = 0 mod 5, p(7n+5) = 0 mod 7, p(11n+6) = 0 mod 11, and versions for powers of 5, 7, 11.",
         status="proven", by="Ramanujan 1919 (5, 7); Watson 1938 (powers of 5, 7, corrected); Atkin 1967 (powers of 11).",
         explained="yes: Dyson's rank (1944) splits the 5 and 7 cases into equal classes; the Andrews-Garvan crank (1988) splits all three. Ahlgren-Boylan (2003): 5, 7, 11 are the only primes with congruences this simple.",
         primes="The moduli are primes. Ono (2000) found congruences for every prime >= 5, but in complicated progressions.",
         check="partitions", refs=["Ramanujan, Proc. Cambridge Phil. Soc. 19 (1919)", "Ahlgren & Boylan, Invent. Math. 153 (2003)", "Ono, Annals of Math. 151 (2000)"]),
    dict(id="R02", area="partitions", title="Congruences for every power 5^a 7^b 11^c",
         source="Ramanujan 1919", claim="p(n) = 0 mod 5^a 7^b 11^c whenever 24n = 1 mod 5^a 7^b 11^c.",
         status="false", by="Chowla 1934: p(243) is not divisible by 7^3. Watson 1938 corrected the 7-power case (7^floor((b+2)/2)).",
         explained="yes (modular forms of level 7^b)", primes="Same primes 5, 7, 11.", check="partitions",
         refs=["Chowla, J. London Math. Soc. 9 (1934)", "Watson, J. reine angew. Math. 179 (1938)"]),
    dict(id="R03", area="partitions", title="Hardy-Ramanujan formula for p(n)",
         source="Hardy & Ramanujan 1918", claim="p(n) ~ exp(pi sqrt(2n/3)) / (4 n sqrt 3), and an asymptotic series that gives p(n) exactly by rounding.",
         status="proven", by="Hardy & Ramanujan 1918; Rademacher 1937 made the series convergent; Bruinier & Ono 2013 a finite algebraic formula.",
         explained="yes: p(n) are coefficients of 1/eta, a modular form; the circle method.",
         primes="None directly. The same exponent is the entropy of a 1-D gas of bosons (see U2).", check="partitions",
         refs=["Hardy & Ramanujan, Proc. London Math. Soc. 17 (1918)", "Bruinier & Ono, Adv. Math. 246 (2013)"]),
    dict(id="R04", area="partitions", title="Parity of p(n) (related, not Ramanujan's)",
         source="Parkin & Shanks 1967", claim="p(n) is odd for half of all n.",
         status="open", by="Best known: both odd and even counts up to X are >> X^(3/4)/(log X loglog X) (Wang, arXiv 2611.10899, 2026 preprint). Density 1/2 unproven.",
         explained="no", primes="None.", check="partitions", refs=["arXiv:2611.10899"]),
    dict(id="R05", area="tau", title="tau(n) is multiplicative",
         source="Ramanujan 1916", claim="tau(mn) = tau(m) tau(n) for coprime m, n, and tau(p^(k+1)) = tau(p) tau(p^k) - p^11 tau(p^(k-1)).",
         status="proven", by="Mordell 1917.", explained="yes: Hecke operators (1937).",
         primes="The recursion is a product over primes: L(Delta, s) has an Euler product with tau(p).", check="tau",
         refs=["Mordell, Proc. Cambridge Phil. Soc. 19 (1917)"]),
    dict(id="R06", area="tau", title="Ramanujan conjecture |tau(p)| <= 2 p^(11/2)",
         source="Ramanujan 1916", claim="|tau(p)| <= 2 p^(11/2) for every prime p.",
         status="proven", by="Deligne 1974, from his proof of the Weil conjectures.",
         explained="yes: tau(p) = p^(11/2)(a + a-bar) with |a| = 1, eigenvalues of Frobenius on a variety's cohomology.",
         primes="A statement about every prime. The general Ramanujan-Petersson conjecture (Maass forms, GL(n)) is still OPEN; Selberg's 1/4 conjecture is open, best bound Kim-Sarnak 2003 (7/64).",
         check="tau", refs=["Deligne, Publ. Math. IHES 43 (1974)", "Kim & Sarnak, JAMS 16 (2003)"]),
    dict(id="R07", area="tau", title="Congruences of tau mod 2, 3, 5, 7, 23, 691",
         source="Ramanujan 1916 and unpublished manuscript", claim="e.g. tau(n) = sigma_11(n) mod 691; tau(n) = n sigma_3(n) mod 7; tau(n) = 0 mod 23 when n is a non-residue mod 23.",
         status="proven", by="Ramanujan, Wilton, Kolberg and others; complete theory Swinnerton-Dyer 1973 and Serre.",
         explained="yes: Galois representations attached to Delta (Deligne 1969) reduce mod these 'exceptional' primes. 691 is the numerator of the Bernoulli number B12.",
         primes="691 reappears in the count of exotic 23-spheres (B01) and in the Leech lattice (B08).", check="tau",
         refs=["Swinnerton-Dyer, LNM 350 (1973)"]),
    dict(id="R08", area="tau", title="Lehmer: tau(n) is never 0",
         source="Lehmer 1947 (on Ramanujan's function)", claim="tau(n) != 0 for all n.",
         status="open", by="Checked for n < 816,212,624,008,487,344,127,999 (Derickx, van Hoeij & Zeng 2013).",
         explained="no", primes="Equivalent to tau(p) != 0 for every prime p.", check="tau",
         refs=["Derickx, van Hoeij & Zeng (2013)", "https://en.wikipedia.org/wiki/Ramanujan_tau_function"]),
    dict(id="R09", area="tau", title="Distribution of tau(p): Sato-Tate",
         source="Serre's question on Ramanujan's function", claim="theta_p, with tau(p) = 2 p^(11/2) cos theta_p, is distributed as (2/pi) sin^2 theta.",
         status="proven", by="Barnet-Lamb, Geraghty, Harris & Taylor 2011.", explained="yes: symmetric power L-functions.",
         primes="A law for the primes' angles.", check="tau", refs=["Barnet-Lamb, Geraghty, Harris, Taylor, Publ. RIMS 47 (2011)"]),
    dict(id="R10", area="tau", title="Primes with tau(p) = 0 mod p",
         source="(follows Ramanujan's tau)", claim="Known: 2, 3, 5, 7, 2411, 7758337633. Are there infinitely many?",
         status="open", by="Nobody knows if there are infinitely many, or infinitely many 'ordinary' primes for tau.",
         explained="no", primes="Directly about primes.", check="tau", refs=["https://en.wikipedia.org/wiki/Ramanujan_tau_function"]),
    dict(id="R11", area="mock theta", title="Mock theta functions (last letter, 1920)",
         source="Last letter to Hardy; lost notebook", claim="17 functions that behave like theta functions near roots of unity but are not; 'mock theta conjectures' and asymptotics.",
         status="proven", by="Definition made precise by Zwegers 2002 (harmonic Maass forms); mock theta conjectures Hickerson 1988; Ramanujan's asymptotic for f(q) Dragonette 1952, exact formula (Andrews-Dragonette conjecture) Bringmann & Ono 2006; 'not a theta function' Griffin, Ono & Rolen 2013.",
         explained="yes since 2002, after 82 years without one",
         primes="Indirect. Physics: counting black-hole microstates in string theory (Dabholkar, Murthy & Zagier 2012), label THEORY (no experiment).",
         check="mock", refs=["Zwegers, PhD thesis (2002)", "Bringmann & Ono, Invent. Math. 165 (2006)", "Dabholkar, Murthy & Zagier, arXiv:1208.4074"]),
    dict(id="R12", area="q-series", title="Rogers-Ramanujan identities and continued fraction",
         source="1913 letter; lost notebook", claim="sum q^(n^2)/(q;q)_n = prod 1/((1-q^(5n+1))(1-q^(5n+4))); closed forms such as R(e^(-2 pi)) = sqrt((5+sqrt5)/2) - (1+sqrt5)/2.",
         status="proven", by="Rogers 1894 (earlier, unknown to Ramanujan); Rogers & Ramanujan 1919; Schur 1917.",
         explained="partly: Lie-algebra and vertex-operator proofs (Lepowsky-Wilson 1984); no single 'reason' for all Ramanujan-type identities.",
         primes="Modulus 5 (a prime). Physics: Baxter's hard-hexagon model (1980), label MODEL.", check="rr", refs=["Baxter, J. Phys. A 13 (1980)"]),
    dict(id="R13", area="notebooks", title="The lost notebook as a whole",
         source="Found by Andrews 1976 at Trinity College", claim="Over 600 formulas without proof.",
         status="proven", by="Andrews & Berndt, five volumes, 2005-2018, prove nearly all entries. Individual entries remain open: e.g. Warnaar notes an identity on page 39 whose generalisation is open.",
         explained="mostly", primes="Some entries on primes and divisor sums.", check=None,
         refs=["Andrews & Berndt, Ramanujan's Lost Notebook I-V (Springer 2005-2018)", "Warnaar, Partial theta functions I"]),
    dict(id="R14", area="notebooks", title="The earlier notebooks",
         source="Notebooks 1903-1914 (3 notebooks, ~3,250 results)", claim="Results stated without proof.",
         status="proven", by="Berndt, Ramanujan's Notebooks Parts I-V (1985-1998): proofs or corrections for the entries; a minority were found wrong (mostly prime-counting claims, R17).",
         explained="mostly", primes="Chapter on primes contains his wrong claims (R17).", check=None,
         refs=["Berndt, Ramanujan's Notebooks I-V (Springer 1985-1998)"]),
    dict(id="R15", area="primes", title="Ramanujan primes and Bertrand's postulate",
         source="Ramanujan 1919 (short proof of Bertrand)", claim="pi(x) - pi(x/2) >= n for all x >= R_n; R_n = 2, 11, 17, 29, 41, ...",
         status="proven", by="Ramanujan 1919; named and studied by Sondow 2009.",
         explained="yes", primes="Directly about primes: R_n is about p_(2n).", check="rprimes", refs=["Sondow, Amer. Math. Monthly 116 (2009)"]),
    dict(id="R16", area="primes", title="Ramanujan's prime-counting inequality",
         source="Notebooks", claim="pi(x)^2 < (e x / log x) pi(x / e) for all large x.",
         status="proven-cond", by="Under RH: true for x > 38,358,837,682 (Dudek & Platt 2016). Unconditionally: true for x >= exp(43.51) (De, arXiv 2408.02591, 2024 preprint). The range between is RH-dependent.",
         explained="yes (follows from strong error terms in the prime number theorem)", primes="Directly about primes.",
         check="rineq", refs=["Dudek & Platt, Exp. Math. 25 (2016)", "arXiv:2408.02591"]),
    dict(id="R17", area="primes", title="Ramanujan's prime-counting claims in the 1913 letter",
         source="First letter to Hardy, notebooks", claim="His series R(x) gives pi(x) with a very small, bounded-looking error.",
         status="false", by="Littlewood 1914: pi(x) - li(x) changes sign infinitely often; error terms are of size sqrt(x) log x (under RH), not small. Hardy called these his main errors.",
         explained="yes: the zeros of zeta (which Ramanujan did not use) control the error.", primes="Directly about primes.",
         check="rx", refs=["Hardy, Ramanujan: Twelve Lectures (1940), ch. 2"]),
    dict(id="R18", area="primes", title="Highly composite numbers, the suppressed part",
         source="Paper 1915; second half cut for paper shortage, printed 1997 (Nicolas & Robin)",
         claim="Under RH, sigma(n)/n < e^gamma log log n for superior highly composite n large.",
         status="open", by="Robin 1984: sigma(n) < e^gamma n loglog n for all n > 5040 IS EQUIVALENT to RH.",
         explained="yes (equivalence), but the statement itself is as open as RH.", primes="Via RH: a statement about all primes.",
         check="robin", refs=["Ramanujan, Ramanujan J. 1 (1997) annotated by Nicolas & Robin", "Robin, J. Math. Pures Appl. 63 (1984)"]),
    dict(id="R19", area="primes", title="Normal number of prime factors",
         source="Hardy & Ramanujan 1917", claim="Almost every n has about loglog n distinct prime factors.",
         status="proven", by="Hardy & Ramanujan 1917; Erdos-Kac 1940 (Gaussian law). Started probabilistic number theory.",
         explained="yes", primes="Directly about primes.", check="omega", refs=["Hardy & Ramanujan, Quart. J. Math. 48 (1917)"]),
    dict(id="R20", area="quadratic forms", title="x^2 + y^2 + 10 z^2",
         source="Ramanujan 1916 (list ending with '...')", claim="The odd numbers not of this form are 3, 7, 21, 31, 33, ... (list incomplete).",
         status="proven-cond", by="Jones & Pall found 679; Gupta 1941 found 2719; Galway: no others below 2e10; Ono & Soundararajan 1997: exactly 18 odd exceptions IF GRH holds. Unconditionally open.",
         explained="partly (GRH needed)", primes="Through GRH and L-functions.", check="ternary",
         refs=["Ono & Soundararajan, Invent. Math. 130 (1997)", "https://en.wikipedia.org/wiki/Ramanujan%27s_ternary_quadratic_form"]),
    dict(id="R21", area="diophantine", title="Brocard-Ramanujan: n! + 1 = m^2",
         source="Brocard 1876, Ramanujan 1913", claim="Only n = 4, 5, 7.",
         status="open", by="No other n below 10^9 (Berndt & Galway 2000); finitely many if the abc conjecture holds (Overholt 1993).",
         explained="no", primes="Wilson-type: n! mod primes.", check="brocard", refs=["Berndt & Galway, Ramanujan J. 4 (2000)"]),
    dict(id="R22", area="diophantine", title="Ramanujan-Nagell: 2^n - 7 = x^2",
         source="Ramanujan 1913", claim="Only n = 3, 4, 5, 7, 15.",
         status="proven", by="Nagell 1948.", explained="yes (algebraic number theory in Q(sqrt -7))",
         primes="Unexpected use: it decides which binary perfect error-correcting codes exist (Shapiro & Slotnick 1959).",
         check="nagell", refs=["Nagell, Norsk Mat. Tidsskr. 30 (1948)"]),
    dict(id="R23", area="diophantine", title="1729 and near-misses to Fermat x^3 + y^3 = z^3 +- 1",
         source="Lost notebook p. 341", claim="Families like 135^3 + 138^3 = 172^3 - 1, 9^3 + 10^3 = 12^3 + 1.",
         status="proven", by="Identities true; Ono & Trebat-Leder 2015 showed Ramanujan was using a K3 surface and elliptic curves of rank 1 decades before these were defined.",
         explained="yes (2015)", primes="Elliptic curves mod p.", check="taxicab", refs=["Ono & Trebat-Leder, Res. Number Theory 2 (2016)"]),
    dict(id="R24", area="pi", title="Series for 1/pi",
         source="Ramanujan 1914", claim="1/pi = (2 sqrt2 / 9801) sum (4k)!(1103 + 26390k) / ((k!)^4 396^(4k)), and 16 others.",
         status="proven", by="J. & P. Borwein 1987; Chudnovsky brothers 1988 (variant used for every pi record since).",
         explained="yes: modular equations and singular moduli.", primes="58 = 2*29; class number theory.", check="pi", refs=["Borwein & Borwein, Pi and the AGM (1987)"]),
    dict(id="R25", area="pi", title="Class invariants and e^(pi sqrt 163)",
         source="1914 paper; notebooks", claim="Tables of class invariants; e^(pi sqrt 163) is within 7.5e-13 of an integer.",
         status="proven", by="Berndt, Chan & Zhang 1997 (class invariants); near-integer explained by the j-invariant and class number 1 (Heegner 1952, Baker, Stark 1967).",
         explained="yes", primes="Same fact makes Euler's n^2 + n + 41 prime for n = 0..39 (163 = 4*41 - 1). Ties to N1 in phase 5.",
         check="heegner", refs=["Berndt, Chan & Zhang, J. reine angew. Math. 1997"]),
    dict(id="R26", area="arithmetic", title="Ramanujan sums c_q(n)",
         source="Ramanujan 1918", claim="Arithmetic functions expand in c_q(n), e.g. sigma(n)/n = (pi^2/6) sum c_q(n)/q^2.",
         status="proven", by="Ramanujan 1918.", explained="yes",
         primes="c_q(n) = mu(q) when gcd(q, n) = 1. REAL USE: Ramanujan periodicity transforms in signal processing (Vaidyanathan 2014), DNA repeat detection.",
         check="csum", refs=["Vaidyanathan, IEEE Trans. Signal Process. 62 (2014)"]),
    dict(id="R27", area="analysis", title="Ramanujan's master theorem",
         source="Quarterly reports 1913", claim="Mellin transform of sum f(k)(-x)^k/k! is Gamma(s) f(-s).",
         status="proven", by="Hardy 1920 (under growth conditions; false without them).", explained="yes",
         primes="None. Use: Feynman integrals (method of brackets, Gonzalez & Moll 2010).", check=None, refs=["Amdeberhan et al., Ramanujan J. 29 (2012)"]),
    dict(id="R28", area="analysis", title="1 + 2 + 3 + ... = -1/12",
         source="Notebooks; second letter 1913", claim="The 'constant' of the series is -1/12.",
         status="proven", by="As zeta(-1) by analytic continuation, or the constant term of smoothed sums (Tao 2010). Not a sum in the usual sense.",
         explained="yes", primes="zeta(-1): reaches the primes only through continuation (see zeta-physics page: Casimir, strings).", check=None,
         refs=["/n-prime/zeta-physics/"]),
    dict(id="R29", area="graphs", title="Ramanujan graphs",
         source="Named after R06 by Lubotzky, Phillips & Sarnak 1988", claim="Optimal expander graphs, built from primes p, q.",
         status="proven", by="LPS 1988, Margulis 1988; every degree (bipartite) Marcus, Spielman & Srivastava 2015.",
         explained="yes", primes="Built from primes. Covered in the thread 'Derive primes from natural occurrences', not repeated here.", check=None,
         refs=["Marcus, Spielman & Srivastava, Annals 182 (2015)"]),
    dict(id="R30", area="geometry", title="Perimeter of an ellipse",
         source="Ramanujan 1914", claim="P ~ pi (a+b)(1 + 3h/(10 + sqrt(4 - 3h))), h = ((a-b)/(a+b))^2.",
         status="proven", by="Error ~ 3h^5/2^17 for small h (Almkvist & Berndt 1988).", explained="yes",
         primes="None. Used in engineering and orbit tools.", check="ellipse", refs=["Almkvist & Berndt, Amer. Math. Monthly 95 (1988)"]),
    dict(id="R31", area="primes", title="Sums of two squares: Landau-Ramanujan",
         source="First letter 1913", claim="Count of n <= x that are sums of two squares ~ K x / sqrt(log x) with an integral correction, K = 0.7642...",
         status="vague", by="Landau 1908 proved the main term. Ramanujan's integral form is a better approximation in practice, but his error claim was not stated precisely.",
         explained="yes (primes 3 mod 4 are the obstruction)", primes="Fermat: depends on primes = 3 mod 4.", check="landau",
         refs=["Moree, 'Counting numbers in multiplicative sets: Landau versus Ramanujan' (2011)"]),
    dict(id="R32", area="tau", title="Riemann hypothesis for L(Delta, s)",
         source="Euler product with tau(p)", claim="All non-trivial zeros on Re s = 6.",
         status="open", by="Part of GRH. Checked numerically far up the line; no proof.", explained="no",
         primes="Its Euler product runs over all primes.", check=None, refs=[]),
    dict(id="R33", area="partitions", title="Partitions detect the primes (2024)",
         source="Craig, van Ittersum & Ono 2024, built on MacMahon and Ramanujan-type q-series",
         claim="n >= 2 is prime iff (3n^3 - 13n^2 + 18n - 8) M1(n) + (12n^2 - 120n + 212) M2(n) - 960 M3(n) = 0.",
         status="proven", by="Craig, van Ittersum & Ono, PNAS 2024 (arXiv:2405.06451).", explained="yes (quasimodular forms)",
         primes="A new exact prime test from partition counts. Not fast, but a genuinely different route to primes.", check="macmahon",
         refs=["arXiv:2405.06451"]),
]

# Part B: maths with no known use, or whose use came late.
STRUCTURES = [
    dict(id="B01", title="Exotic spheres", year="1956 (Milnor)",
         what="Spheres that are the same shape topologically but not smoothly: 28 kinds of 7-sphere.",
         use="none known in engineering", physics="Witten 1985 used them in gravitational anomalies (THEORY).",
         primes="PROVEN: the count bP_(4k) contains the numerator of the Bernoulli number B_2k/k, so irregular primes enter topology. For 23-spheres the prime is 691, Ramanujan's tau prime.",
         status="exists, classified (Kervaire-Milnor 1963) except a few dimensions", check="exotic"),
    dict(id="B02", title="Exotic R^4", year="1982-87 (Freedman, Donaldson, Taubes)",
         what="Uncountably many smooth structures on ordinary 4-dimensional space; no other dimension has any.",
         use="none known", physics="Brans 1994, Asselmeyer-Maluga & Krol: exotic smoothness could act as a source of gravity or dark matter (SPECULATIVE, untested). Our spacetime is 4-D, the one dimension where this happens; nobody knows why.",
         primes="none known", status="proven to exist; no explicit global description", check=None),
    dict(id="B03", title="Smooth 4-D Poincare conjecture", year="open",
         what="Is every smooth homotopy 4-sphere the standard one?", use="none", physics="none",
         primes="none", status="OPEN (the only dimension left)", check=None),
    dict(id="B04", title="Kervaire invariant one manifolds", year="1960-2024",
         what="Twisted manifolds exist exactly in dimensions 2, 6, 14, 30, 62 and 126.",
         use="none known", physics="none known",
         primes="none (dimensions are 2^k - 2)", status="settled: Hill-Hopkins-Ravenel 2009 (none >= 254), Lin-Wang-Xu Dec 2024 (126 exists, computer-assisted).", check=None),
    dict(id="B05", title="Homotopy groups of spheres", year="1930s-",
         what="Ways to wrap spheres around spheres; an infinite, irregular table still not computed.",
         use="none direct", physics="Anomaly cancellation and solitons use a few low groups (THEORY/LAW in condensed matter).",
         primes="PROVEN: the 'image of J' part has order = denominator of B_2k/4k (Adams 1966), set by primes p with p-1 | 2k.",
         status="partly computed", check="imageJ"),
    dict(id="B06", title="Monster group and monstrous moonshine", year="1973-1992",
         what="The largest sporadic simple group, ~8e53 elements; its representations match coefficients of the j-function (196884 = 196883 + 1).",
         use="none known", physics="Built from a string-theory-like vertex algebra (Frenkel-Lepowsky-Meurman 1988; Borcherds 1992). Witten 2007 proposed it as symmetry of 3-D quantum gravity (SPECULATIVE; Maloney-Witten 2010 found problems).",
         primes="PROVEN: the 15 primes dividing its order are exactly the primes p where X0(p)+ has genus 0 (Ogg 1975), explained by moonshine.",
         status="proven (Borcherds 1992); 'why the Monster' unexplained", check="monster"),
    dict(id="B07", title="Mathieu and umbral moonshine", year="2010-2016",
         what="K3 surfaces' elliptic genus decomposes into representations of the group M24, via mock modular forms (Ramanujan's R11).",
         use="none known", physics="String theory on K3 (THEORY). No K3 sigma model has M24 symmetry (Gaberdiel, Hohenegger & Volpato 2011): nobody knows where M24 acts.",
         primes="mock theta functions; Ramanujan link", status="module existence proven (Gannon 2016; umbral: Duncan, Griffin & Ono 2015); the physical reason is unknown", check=None),
    dict(id="B08", title="E8 lattice and Leech lattice", year="1880s / 1967",
         what="Densest sphere packings in 8 and 24 dimensions (Viazovska 2016; Cohn et al. 2017).",
         use="REAL: error-correcting codes (Golay code), quantisation; E8 seen in experiment in the magnet CoNb2O6 (Coldea et al., Science 2010), label LAW.",
         physics="E8 symmetry in a quantum spin chain near its critical point (measured mass ratio = golden ratio).",
         primes="PROVEN: Leech lattice vector counts are (65520/691)(sigma_11(m) - tau(m)), Ramanujan's tau and 691 again.", status="proven", check="leech"),
    dict(id="B09", title="Calabi-Yau manifolds", year="1957 / 1977",
         what="Ricci-flat Kahler manifolds.", use="none outside physics/maths",
         physics="Extra dimensions in string theory (THEORY, no experiment). Mirror symmetry solved maths counting problems (use for maths).",
         primes="PROVEN for rigid Calabi-Yau threefolds over Q: their point counts mod p come from modular forms (Gouvea-Yui 2011).", status="exist; physical role untested", check=None),
    dict(id="B10", title="p-adic numbers and adeles", year="1897 (Hensel)",
         what="A number system for each prime p, where closeness means divisibility by p.",
         use="REAL: computer algebra (Hensel lifting), some cryptanalysis.", physics="p-adic strings (Volovich 1987; Freund & Witten 1987 adelic product formula): THEORY, no experiment.",
         primes="Built from primes.", status="standard maths", check=None),
    dict(id="B11", title="Banach-Tarski paradox", year="1924",
         what="A ball can be cut into 5 pieces and rebuilt into two balls of the same size.",
         use="none", physics="none: the pieces are not measurable, so no physical object can be cut this way. Proposed links to hadron physics (Augenstein 1984) are fringe.",
         primes="none", status="proven (uses the axiom of choice)", check=None),
    dict(id="B12", title="Large cardinals", year="1930-", what="Infinities far beyond those used anywhere else.",
         use="none", physics="none", primes="none known; they do decide some statements about finite combinatorics (Harvey Friedman).", status="consistency unprovable", check=None),
    dict(id="B13", title="Primes as knots (arithmetic topology)", year="1963 (Mazur) -",
         what="A dictionary: primes behave like knots, Spec Z like a 3-sphere, the Legendre symbol like a linking number.",
         use="none yet", physics="Knot theory itself is used (DNA, topological quantum computing).",
         primes="ANALOGY (rigorous dictionary, not an identity).", status="research programme (Morishita)", check=None),
    dict(id="B14", title="Quaternions and octonions", year="1843",
         what="4-D and 8-D number systems; only dimensions 1, 2, 4, 8 work (Adams 1960, Hopf invariant one).",
         use="REAL for quaternions (3-D rotation in graphics, spacecraft); octonions none proven",
         physics="Octonions and the Standard Model (Furey and others): THEORY/SPECULATIVE.", primes="none", status="proven", check=None),
]

# Maths that was "useless" until a use arrived (year found -> year of first use).
LAG = [
    ("Conic sections -> planetary orbits", -200, 1609),
    ("Complex numbers -> AC circuits", 1545, 1893),
    ("Non-Euclidean geometry -> general relativity", 1830, 1915),
    ("Quaternions -> 3-D graphics / spacecraft", 1843, 1985),
    ("Group theory -> quark model", 1832, 1964),
    ("Radon transform -> CT scanner", 1917, 1971),
    ("Prime number theory -> RSA", 1801, 1977),
    ("Finite fields -> Reed-Solomon codes", 1830, 1960),
    ("Elliptic curves -> ECC crypto", 1850, 1985),
    ("Knot theory -> DNA topology", 1867, 1985),
    ("Ramanujan-Nagell -> perfect codes", 1913, 1959),
    ("Ramanujan sums -> signal processing", 1918, 2014),
    ("Mock theta -> black hole counting (theory)", 1920, 2012),
    ("E8 lattice -> CoNb2O6 magnet", 1888, 2010),
]

UNEXPECTED = [
    dict(id="U1", title="One Bernoulli number links three worlds",
         text="The prime 691 (numerator of B12) controls Ramanujan's tau congruence, the number of exotic 23-dimensional spheres, and the vector counts of the Leech lattice. All three are proven and all three trace back to the same Eisenstein series E12. The Leech constant 65520 is also the order of the image of J in stem 23, from the same B12. Known to specialists, but it is a clean example of one number governing tau-arithmetic, topology and sphere packing.",
         prime=True),
    dict(id="U2", title="Emergence with a measurable onset: the shape of a random partition",
         text="A random partition of n, drawn as a staircase and shrunk by sqrt(n), converges to the curve e^(-pi x/sqrt6) + e^(-pi y/sqrt6) = 1 (Vershik 1996). This is an emergent law (it appears only in large numbers, like temperature) with a known scale: we measure the distance to the curve against n and find the onset size where the shape is within 5% of the limit.",
         prime=False),
    dict(id="U3", title="Rank fails at 11, crank does not",
         text="Dyson's rank splits partitions into 5 and 7 equal classes but not 11; the crank does all three. A combinatorial statistic that is 'blind' to one prime and not others.",
         prime=True),
]


# ================================================================ helpers
@njit(cache=True)
def _partitions_mod(N, M):
    p = np.zeros(N + 1, np.int64)
    p[0] = 1
    for n in range(1, N + 1):
        s = 0
        k = 1
        while True:
            g1 = k * (3 * k - 1) // 2
            if g1 > n:
                break
            g2 = k * (3 * k + 1) // 2
            t = p[n - g1]
            if g2 <= n:
                t += p[n - g2]
            if k % 2 == 1:
                s = (s + t) % M
            else:
                s = (s - t) % M
            k += 1
        p[n] = s % M
    return p


def partitions_exact(N):
    p = [0] * (N + 1)
    p[0] = 1
    for n in range(1, N + 1):
        s, k = 0, 1
        while True:
            g1 = k * (3 * k - 1) // 2
            if g1 > n:
                break
            g2 = g1 + k
            t = p[n - g1] + (p[n - g2] if g2 <= n else 0)
            s += t if k % 2 else -t
            k += 1
        p[n] = s
    return p


def _gen_partitions(n):
    """All partitions of n as non-increasing tuples (for small n)."""
    out = []

    def rec(rem, mx, cur):
        if rem == 0:
            out.append(tuple(cur))
            return
        for k in range(min(rem, mx), 0, -1):
            cur.append(k)
            rec(rem - k, k, cur)
            cur.pop()
    rec(n, n, [])
    return out


def _rank(lam):
    return lam[0] - len(lam)


def _crank(lam):
    ones = lam.count(1)
    if ones == 0:
        return lam[0]
    return sum(1 for x in lam if x > ones) - ones


def tau_series(N):
    """tau(1..N) exactly: Delta = q (eta^3)^8, eta^3 = sum (-1)^k (2k+1) q^(k(k+1)/2)."""
    terms = []
    k = 0
    while k * (k + 1) // 2 <= N:
        terms.append((k * (k + 1) // 2, (-1) ** k * (2 * k + 1)))
        k += 1
    S = np.zeros(N, dtype=object)
    S[0] = 1
    S[1:] = 0
    for _ in range(8):
        T = np.zeros(N, dtype=object)
        T[:] = 0
        for sh, c in terms:
            if sh >= N:
                break
            T[sh:] += c * S[:N - sh]
        S = T
    tau = [0] + [int(x) for x in S]   # tau[n] = coefficient of q^n, n = 1..N
    return tau[:N + 1]


def sigma_k(n, k):
    s = 0
    d = 1
    while d * d <= n:
        if n % d == 0:
            s += d ** k
            if d * d != n:
                s += (n // d) ** k
        d += 1
    return s


def _primes_upto(n):
    s = np.ones(n + 1, bool)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]


@njit(cache=True)
def _sigma_sieve(N):
    s = np.zeros(N + 1, np.int64)
    for d in range(1, N + 1):
        for m in range(d, N + 1, d):
            s[m] += d
    return s


@njit(cache=True)
def _omega_sieve(N):
    w = np.zeros(N + 1, np.int32)
    for p in range(2, N + 1):
        if w[p] == 0:
            for m in range(p, N + 1, p):
                w[m] += 1
    return w


@njit(cache=True)
def _two_squares(N):
    a = np.zeros(N + 1, np.bool_)
    x = 0
    while x * x <= N:
        y = x
        while x * x + y * y <= N:
            a[x * x + y * y] = True
            y += 1
        x += 1
    return a


@njit(cache=True)
def _ternary(N, S):
    r = np.zeros(N + 1, np.bool_)
    z = 0
    while 10 * z * z <= N:
        off = 10 * z * z
        for i in range(0, N + 1 - off):
            if S[i]:
                r[i + off] = True
        z += 1
    return r


# ================================================================== checks
def check_partitions(N, out, quick):
    t = time.time()
    M = 2 * 3 * 25 * 49 * 121 * 13 * 17 * 19 * 23 * 29 * 31
    p = _partitions_mod(N, M)
    res = {}
    for (l, b) in [(5, 4), (7, 5), (11, 6), (25, 24), (49, 47), (121, 116)]:
        idx = np.arange(b, N + 1, l)
        res[f"p({l}n+{b}) = 0 mod {l}"] = bool(np.all(p[idx] % l == 0))
    # 7^3 failure (Chowla): 24*243 = 5832 = 1 mod 343 but p(243) not 0 mod 343
    pe = partitions_exact(max(1100, 250))
    res["Chowla: 24*243 = 1 mod 343"] = (24 * 243) % 343 == 1
    res["Chowla: p(243) mod 343 != 0 (R02 false)"] = pe[243] % 343 != 0
    # Ahlgren-Boylan: no simple congruence for primes 13..31
    found = []
    for l in (13, 17, 19, 23, 29, 31):
        for b in range(l):
            idx = np.arange(b, N + 1, l)
            if np.all(p[idx] % l == 0):
                found.append((l, b))
    res["no p(ln+b) = 0 mod l for l = 13..31"] = (len(found) == 0)
    # Hardy-Ramanujan-Rademacher at n = 1000 (exact) and leading-term error
    import mpmath as mp
    mp.mp.dps = 60

    def rademacher(n, K):
        tot = mp.mpf(0)
        for k in range(1, K + 1):
            A = mp.mpf(0)
            for h in range(k):
                if math.gcd(h, k) == 1:
                    s = mp.mpf(0)
                    for r in range(1, k):
                        s += (mp.mpf(r) / k - mp.floor(mp.mpf(r) / k) - mp.mpf(1) / 2) * (mp.mpf(h * r) / k - mp.floor(mp.mpf(h * r) / k) - mp.mpf(1) / 2)
                    A += mp.e ** (mp.pi * 1j * (s - mp.mpf(2 * n * h) / k))
            lam = mp.sqrt(n - mp.mpf(1) / 24)
            tot += mp.re(A) * mp.sqrt(k) * mp.diff(lambda x: mp.sinh(mp.pi / k * mp.sqrt(mp.mpf(2) / 3 * (x - mp.mpf(1) / 24))) / mp.sqrt(x - mp.mpf(1) / 24), n)
        return tot / (mp.pi * mp.sqrt(2))
    nR = 200 if quick else 1000
    val = rademacher(nR, 12 if quick else 40)
    res[f"Rademacher series rounds to p({nR})"] = int(mp.nint(val)) == pe[nR]
    hr = [(n, float(mp.e ** (mp.pi * mp.sqrt(2 * n / mp.mpf(3))) / (4 * n * mp.sqrt(3)) / pe[n] - 1)) for n in (10, 100, 1000)]
    # parity
    par = p % 2
    odd_frac = [(int(x), float(par[1:x + 1].mean())) for x in (10**3, 10**4, 10**5, N) if x <= N]
    # rank / crank at small n
    rc = {}
    for (l, b) in [(5, 4), (7, 5), (11, 6)]:
        n = b + l * (1 if quick else 2) if l != 11 else 6 + 11 * (1 if quick else 2)
        parts = _gen_partitions(n)
        r = [sum(1 for lam in parts if _rank(lam) % l == j) for j in range(l)]
        c = [sum(1 for lam in parts if (_crank(lam) % l) == j) for j in range(l)]
        rc[f"mod {l}, n={n}"] = dict(p=len(parts), rank=r, crank=c, rank_equal=len(set(r)) == 1, crank_equal=len(set(c)) == 1)
    res["rank splits mod 5 and 7 equally"] = rc[[k for k in rc if k.startswith("mod 5")][0]]["rank_equal"] and rc[[k for k in rc if k.startswith("mod 7")][0]]["rank_equal"]
    res["rank fails mod 11"] = not rc[[k for k in rc if k.startswith("mod 11")][0]]["rank_equal"]
    res["crank splits mod 5, 7, 11 equally"] = all(v["crank_equal"] for v in rc.values())
    # figure r01: residues of p(n) mod 5, 7, 11 on a grid
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.6), dpi=110)
    for ax, (l, b, col) in zip(axs, [(5, 4, BLUE), (7, 5, ORANGE), (11, 6, AQUA)]):
        rows = 40
        G = (p[:l * rows] % l == 0).reshape(rows, l)
        img = np.zeros((rows, l, 3))
        rgb = tuple(int(col[i:i + 2], 16) / 255 for i in (1, 3, 5))
        faint = tuple(int(FAINT[i:i + 2], 16) / 255 for i in (1, 3, 5))
        for i in range(rows):
            for j in range(l):
                img[i, j] = rgb if G[i, j] else faint
        ax.imshow(img, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(l))
        ax.set_xlabel(f"n mod {l}")
        ax.set_ylabel("row (n div %d)" % l)
        ax.set_title(f"by {l}: column {b} always full", color=col, fontsize=14)
    fig.suptitle("R01  Ramanujan's partition congruences: one full column lights up for 5, 7 and 11", color=INK, x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "r01_partition_congruences.jpg"))
    # figure r02: rank vs crank
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), dpi=110)
    for ax, (k, v) in zip(axs, rc.items()):
        l = len(v["rank"])
        x = np.arange(l)
        ax.bar(x - 0.2, v["rank"], 0.4, color=ORANGE, label="rank")
        ax.bar(x + 0.2, v["crank"], 0.4, color=AQUA, label="crank")
        ax.set_title(k + (" : rank fails" if not v["rank_equal"] else ""), color=RED if not v["rank_equal"] else INK)
        ax.set_xlabel("class (statistic mod l)")
        ax.set_xticks(x)
    axs[0].set_ylabel("number of partitions")
    axs[0].legend()
    fig.suptitle("R01/U3  Why the congruences hold: the crank splits partitions into equal piles; Dyson's rank fails at 11", color=INK, x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "r02_rank_crank.jpg"))
    return dict(passed=res, hardy_ramanujan_rel_error=hr, odd_fraction=odd_frac, rank_crank=rc, N=N, seconds=round(time.time() - t, 1)), pe


def check_tau(N, out):
    t = time.time()
    tau = tau_series(N)
    res = {}
    res["tau(1..6) = 1, -24, 252, -1472, 4830, -6048"] = tau[1:7] == [1, -24, 252, -1472, 4830, -6048]
    res["multiplicative on coprime pairs (sample)"] = all(tau[m * n] == tau[m] * tau[n] for m in range(2, 60) for n in range(2, 60) if math.gcd(m, n) == 1 and m * n <= N)
    ps = [int(q) for q in _primes_upto(N)]
    res["Hecke: tau(p^2) = tau(p)^2 - p^11"] = all(tau[q * q] == tau[q] ** 2 - q ** 11 for q in ps if q * q <= N)
    res["Deligne bound |tau(p)| <= 2 p^5.5 for all p <= N"] = all(abs(tau[q]) <= 2 * q ** 5.5 for q in ps)
    res["Lehmer: tau(n) != 0 for n <= N"] = all(tau[n] != 0 for n in range(1, N + 1))
    s11 = lambda n: sigma_k(n, 11)
    rng = range(1, min(N, 3000) + 1)
    res["tau(n) = sigma_11(n) mod 691"] = all((tau[n] - s11(n)) % 691 == 0 for n in rng)
    res["tau(n) = n sigma_3(n) mod 7"] = all((tau[n] - n * sigma_k(n, 3)) % 7 == 0 for n in rng)
    res["tau(n) = n sigma_9(n) mod 25 (n coprime to 5)"] = all((tau[n] - n * sigma_k(n, 9)) % 25 == 0 for n in rng if n % 5)
    res["tau(n) = n^2 sigma_7(n) mod 27 (n coprime to 3)"] = all((tau[n] - n * n * sigma_k(n, 7)) % 27 == 0 for n in rng if n % 3)
    res["tau(n) = 0 mod 23 if (n|23) = -1"] = all(tau[n] % 23 == 0 for n in rng if pow(n % 23, 11, 23) == 22)
    res["tau(n) odd iff n odd square"] = all((tau[n] % 2 == 1) == (n % 2 == 1 and math.isqrt(n) ** 2 == n) for n in range(1, N + 1))
    nonord = [q for q in ps if tau[q] % q == 0]
    res["non-ordinary primes <= N are 2, 3, 5, 7, 2411"] = nonord == [q for q in (2, 3, 5, 7, 2411) if q <= N]
    # Sato-Tate
    th = np.array([math.acos(max(-1.0, min(1.0, tau[q] / (2 * q ** 5.5)))) for q in ps])
    from scipy import stats
    cdf = lambda x: (x - np.sin(2 * x) / 2) / math.pi
    ks = stats.kstest(th, cdf)
    res["Sato-Tate: KS test does not reject (p > 0.01)"] = ks.pvalue > 0.01
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=110)
    ax = axs[0]
    x = np.array(ps, float)
    ax.scatter(x, [tau[q] / q ** 5.5 for q in ps], s=4, color=BLUE, label="tau(p) / p^5.5")
    ax.axhline(2, color=RED, lw=1.5, label="Deligne bound +-2 (proven 1974)")
    ax.axhline(-2, color=RED, lw=1.5)
    ax.set_xlabel("prime p")
    ax.set_title("tau(p) never leaves the band")
    ax.set_ylim(-2.6, 2.9)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor=BG, edgecolor=FAINT)
    ax = axs[1]
    ax.hist(th, bins=40, density=True, color=BLUE, alpha=0.85, label=f"{len(ps)} primes p <= {N}")
    g = np.linspace(0, math.pi, 300)
    ax.plot(g, 2 / math.pi * np.sin(g) ** 2, color=ORANGE, lw=2.5, label="Sato-Tate law (2/pi) sin^2")
    ax.set_xlabel("angle theta_p, tau(p) = 2 p^5.5 cos theta_p")
    ax.set_title(f"Angles follow the law (KS p = {ks.pvalue:.2f})")
    ax.legend(loc="upper right")
    fig.suptitle("R06/R09  Ramanujan's tau at primes: proven bound and proven distribution", color=INK, x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "r03_tau.jpg"))
    return dict(passed=res, N=N, nonordinary=nonord, sato_tate_ks_p=round(float(ks.pvalue), 4), n_primes=len(ps), seconds=round(time.time() - t, 1)), tau


def check_primes(out, quick):
    t = time.time()
    from .sieve import primes_between
    from .lucy import prime_pi
    LIM = 2 * 10**7 if quick else 2 * 10**8
    P = primes_between(0, LIM).astype(np.int64)
    res = {}
    # Ramanujan primes: R_n = 1 + largest x <= limit with pi(x) - pi(x/2) = n - 1... compute directly
    nmax = 2000 if quick else 20000
    # pi(x) - pi(x/2) on integers up to bound (p_{2n} * 1.5 is plenty)
    X = int(P[min(len(P) - 1, 3 * nmax)]) + 10
    piarr = np.zeros(X + 1, np.int32)
    piarr[P[P <= X]] = 1
    piarr = np.cumsum(piarr)
    f = piarr[np.arange(X + 1)] - piarr[np.arange(X + 1) // 2]
    R = []
    # R_n = smallest r with f(x) >= n for all x >= r  =>  1 + max{x : f(x) < n}
    mx = np.full(f.max() + 2, -1, np.int64)
    np.maximum.at(mx, f, np.arange(X + 1))
    # max x with f(x) < n  = max over v < n of mx[v]
    cm = np.maximum.accumulate(mx)
    for n in range(1, nmax + 1):
        R.append(int(cm[n - 1]) + 1)
    res["R_1..R_5 = 2, 11, 17, 29, 41"] = R[:5] == [2, 11, 17, 29, 41]
    res["every R_n is prime"] = bool(np.all(np.isin(R, P)))
    ratio = [(n, R[n - 1] / int(P[2 * n - 1])) for n in (10, 100, 1000, nmax)]
    # Ramanujan's inequality: violations among x = primes <= LIM
    pix = np.arange(1, len(P) + 1, dtype=np.float64)
    pix_e = np.searchsorted(P, P / math.e, side="right").astype(np.float64)
    lhs = pix ** 2
    rhs = math.e * P / np.log(P) * pix_e
    bad = P[(lhs >= rhs) & (P > 2)]
    # the published largest counterexample, checked with Lucy pi(x)
    X0 = 38358837677
    def holds(x):
        a = prime_pi(x)
        b = prime_pi(int(x / math.e))
        return a * a < math.e * x / math.log(x) * b, a, b
    h0 = holds(X0)
    h1 = holds(38358837683)
    res["Ramanujan inequality fails at 38358837677 (largest known)"] = not h0[0]
    res["... and holds at 38358837683"] = h1[0]
    # Robin
    NR = 10**6 if quick else 10**7
    sig = _sigma_sieve(NR)
    n = np.arange(3, NR + 1)
    ratio_r = sig[3:] / (n * np.log(np.log(n)))
    eg = math.exp(0.5772156649015329)
    viol = n[ratio_r >= eg]
    res["Robin: the 27 known exceptions (26 with n >= 3) end at 5040"] = len(viol) == 26 and int(viol.max()) == 5040
    res[f"Robin holds for 5040 < n <= {NR}"] = bool(np.all(ratio_r[n > 5040] < eg))
    # Hardy-Ramanujan omega
    w = _omega_sieve(NR)
    mean_w = float(w[2:].mean())
    # Landau-Ramanujan
    NL = 10**7 if quick else 10**8
    S2 = _two_squares(NL)
    import mpmath as mp
    K = 0.76422365358922066299
    counts = {}
    for x in [10**k for k in range(4, int(round(math.log10(NL))) + 1)]:
        B = int(S2[1:x + 1].sum())
        landau = K * x / math.sqrt(math.log(x))
        raman = K * float(mp.quad(lambda u: 1 / mp.sqrt(mp.log(u)), [2, x]))
        counts[x] = dict(B=B, landau=landau, ramanujan=raman, rel_landau=landau / B - 1, rel_ramanujan=raman / B - 1)
    res["Ramanujan's integral beats Landau's main term at every 10^k tested"] = all(abs(v["rel_ramanujan"]) < abs(v["rel_landau"]) for v in counts.values())
    # R(x) vs pi(x): Ramanujan's claim of tiny error
    known = {10**k: v for k, v in zip(range(1, 17), [4, 25, 168, 1229, 9592, 78498, 664579, 5761455, 50847534, 455052511, 4118054813, 37607912018, 346065536839, 3204941750802, 29844570422669, 279238341033925])}
    mp.mp.dps = 30
    rx = {x: float(mp.riemannr(x) - v) for x, v in known.items()}
    res["R(x) - pi(x) grows and changes sign (claim of tiny error false)"] = (max(abs(v) for v in rx.values()) > 1e5) and (min(rx.values()) < 0 < max(rx.values()))
    # figure r04: Robin + Ramanujan primes
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=110)
    ax = axs[0]
    hc = []
    best = 0
    for i in range(len(n)):
        if sig[n[i]] / n[i] > best:
            best = sig[n[i]] / n[i]
            hc.append(i)
    hc = np.array(hc)
    hc = hc[n[hc] >= 30]
    ax.semilogx(n[hc], ratio_r[hc], "o", ms=3.5, color=BLUE, label="record values of sigma(n)/(n loglog n)")
    ax.axhline(eg, color=RED, lw=1.8, label="e^gamma = 1.781 (a point above it after 5040 = RH false)")
    ax.axvline(5040, color=MUTED, ls=":", lw=1)
    ax.text(5400, 1.62, "5040", color=MUTED)
    ax.set_ylim(1.6, 2.05)
    ax.set_xlabel("n")
    ax.set_title("R18  Robin's form of RH (open)")
    ax.legend(loc="upper right")
    ax = axs[1]
    nn = np.arange(1, nmax + 1)
    ax.plot(nn, np.array(R) / P[2 * nn - 1], color=ORANGE, lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("R_n / p_2n")
    ax.set_title("R15  Ramanujan primes vs the 2n-th prime")
    fig.suptitle("Ramanujan and the primes: one open (RH-equivalent) and one proven", color=INK, x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "r04_robin_rprimes.jpg"))
    return dict(passed=res, ramanujan_primes_first=R[:10], R_over_p2n=ratio, ineq_violations_at_primes=dict(count=int(len(bad)), first=[int(v) for v in bad[:10]], last=[int(v) for v in bad[-10:]]), ineq_lim=LIM,
                lucy_38358837677=dict(pi_x=h0[1], pi_x_over_e=h0[2]), robin_N=NR, robin_exceptions=[int(v) for v in viol],
                omega_mean=mean_w, loglogN=math.log(math.log(NR)), landau=counts, R_minus_pi=rx, seconds=round(time.time() - t, 1))


def check_misc(out, quick, pe, tau):
    t = time.time()
    import mpmath as mp
    res = {}
    info = {}
    # ternary form
    NT = 10**6 if quick else 10**7
    S2 = _two_squares(NT)
    T = _ternary(NT, S2)
    odd_ex = [int(i) for i in range(1, NT + 1, 2) if not T[i]]
    res[f"x^2+y^2+10z^2 odd exceptions <= {NT} = the 18"] = odd_ex == [3, 7, 21, 31, 33, 43, 67, 79, 87, 133, 217, 219, 223, 253, 307, 391, 679, 2719]
    info["ternary_odd_exceptions"] = odd_ex
    # Brocard
    NB = 2000 if quick else 100000
    from .sieve import primes_between
    mods = [int(q) for q in primes_between(NB + 1, NB + 4000)[:40]]
    fac = [1] * len(mods)
    surv = []
    for n in range(1, NB + 1):
        ok = True
        for i, q in enumerate(mods):
            fac[i] = fac[i] * n % q
            if ok and pow((fac[i] + 1) % q, (q - 1) // 2, q) == q - 1:
                ok = False
        if ok:
            surv.append(n)
    sq = [n for n in surv if math.isqrt(math.factorial(n) + 1) ** 2 == math.factorial(n) + 1]
    res[f"Brocard: n!+1 square for n <= {NB} only at 4, 5, 7"] = sq == [4, 5, 7]
    # Ramanujan-Nagell
    rn = [n for n in range(3, 400) if math.isqrt(2**n - 7) ** 2 == 2**n - 7]
    res["Ramanujan-Nagell: n = 3, 4, 5, 7, 15 (n < 400)"] = rn == [3, 4, 5, 7, 15]
    # taxicab
    cubes = {}
    for a in range(1, 50):
        for b in range(a, 50):
            cubes.setdefault(a**3 + b**3, []).append((a, b))
    taxi = min(k for k, v in cubes.items() if len(v) >= 2)
    res["1729 is the least sum of two cubes in two ways"] = taxi == 1729
    res["near-Fermat identities (lost notebook)"] = (9**3 + 10**3 == 12**3 + 1 and 135**3 + 138**3 == 172**3 - 1
                                                    and 791**3 + 812**3 == 1010**3 - 1 and 11161**3 + 11468**3 == 14258**3 + 1)
    # 1/pi series
    mp.mp.dps = 120
    s = mp.mpf(0)
    digs = []
    for k in range(8):
        s += mp.factorial(4 * k) * (1103 + 26390 * k) / (mp.factorial(k) ** 4 * mp.mpf(396) ** (4 * k))
        approx = 9801 / (2 * mp.sqrt(2) * s)
        digs.append(float(-mp.log10(abs(approx - mp.pi))))
    res["1/pi series: about 8 digits per term"] = 7.5 < (digs[-1] - digs[0]) / 7 < 8.5
    info["pi_digits_per_term"] = digs
    # Heegner numbers
    hee = {}
    for d in (7, 11, 19, 43, 67, 163):
        A = (d + 1) // 4
        run = 0
        while True:
            v = run * run + run + A
            if v < 2 or any(v % q == 0 for q in range(2, math.isqrt(v) + 1)):
                break
            run += 1
        x = mp.e ** (mp.pi * mp.sqrt(d))
        hee[d] = dict(A=A, prime_run=run, dist_to_integer=float(abs(x - mp.nint(x))))
    res["n^2+n+(d+1)/4 prime for n < (d-3)/4 at every Heegner d"] = all(v["prime_run"] == (d - 3) // 4 for d, v in hee.items())
    res["e^(pi sqrt163) within 1e-12 of an integer"] = hee[163]["dist_to_integer"] < 1e-12
    info["heegner"] = hee
    # Rogers-Ramanujan
    NQ = 300 if quick else 1000
    G = [0] * (NQ + 1)
    n = 0
    while n * n <= NQ:
        c = [0] * (NQ + 1)
        c[n * n] = 1
        for k in range(1, n + 1):          # divide by (1 - q^k)
            for i in range(k, NQ + 1):
                c[i] += c[i - k]
        G = [a + b for a, b in zip(G, c)]
        n += 1
    Pr = [0] * (NQ + 1)
    Pr[0] = 1
    for m in range(1, NQ + 1):
        if m % 5 in (1, 4):
            for i in range(m, NQ + 1):
                Pr[i] += Pr[i - m]
    res[f"Rogers-Ramanujan identity to q^{NQ}"] = G == Pr
    mp.mp.dps = 40
    q = mp.e ** (-2 * mp.pi)
    cf = mp.mpf(1)
    for k in range(60, 0, -1):
        cf = 1 + q ** k / cf
    Rq = q ** (mp.mpf(1) / 5) / cf
    closed = mp.sqrt((5 + mp.sqrt(5)) / 2) - (1 + mp.sqrt(5)) / 2
    res["R(e^-2pi) = sqrt((5+sqrt5)/2) - (1+sqrt5)/2"] = abs(Rq - closed) < mp.mpf(10) ** -30
    # mock theta f(q) coefficients vs Ramanujan's asymptotic
    NM = 300 if quick else 800
    f = [0] * (NM + 1)
    n = 0
    while n * n <= NM:
        c = [0] * (NM + 1)
        c[n * n] = 1
        for k in range(1, n + 1):
            for _ in range(2):             # divide by (1 + q^k) twice
                for i in range(k, NM + 1):
                    c[i] -= c[i - k]
        f = [a + b for a, b in zip(f, c)]
        n += 1
    mp.mp.dps = 30
    rat = []
    for m in range(50, NM + 1, 50):
        asym = (-1) ** (m - 1) * mp.e ** (mp.pi * mp.sqrt(mp.mpf(m) / 6 - mp.mpf(1) / 144)) / (2 * mp.sqrt(m - mp.mpf(1) / 24))
        rat.append((m, float(f[m] / asym)))
    res["mock theta f(q): coefficient / Ramanujan asymptotic -> 1"] = abs(rat[-1][1] - 1) < 0.02
    info["mock_ratio"] = rat
    # Ramanujan sums: sigma(n)/n = pi^2/6 sum c_q(n)/q^2
    def cq(qq, nn):
        return sum(math.cos(2 * math.pi * h * nn / qq) for h in range(1, qq + 1) if math.gcd(h, qq) == 1)
    Q = 400 if quick else 1500
    for nn in (12,):
        approx = math.pi ** 2 / 6 * sum(cq(qq, nn) / qq ** 2 for qq in range(1, Q + 1))
        res["sigma(12)/12 from Ramanujan sums (within 1%)"] = abs(approx - 28 / 12) / (28 / 12) < 0.01
        info["csum_12"] = approx
    # ellipse
    mp.mp.dps = 30
    ell = []
    for bovera in (0.9, 0.5, 0.2, 0.05, 0.0):
        a, b = 1.0, bovera
        exact = 4 * a * mp.ellipe(1 - (b / a) ** 2)
        h = ((a - b) / (a + b)) ** 2
        r2 = math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))
        ell.append((bovera, float(r2 / exact - 1)))
    res["ellipse formula: error < 1e-9 at b/a = 0.9, < 5e-4 at b/a = 0"] = abs(ell[0][1]) < 1e-9 and abs(ell[-1][1]) < 5e-4
    info["ellipse_rel_error"] = ell
    # MacMahon: partitions detect primes
    NMm = 150 if quick else 400
    E = [[0] * (NMm + 1) for _ in range(4)]
    E[0][0] = 1
    for s_ in range(1, NMm + 1):
        fs = [0] * (NMm + 1)
        for m in range(1, NMm // s_ + 1):
            fs[m * s_] = m
        for a in (3, 2, 1):
            prev = E[a - 1]
            nz = [(i, v) for i, v in enumerate(prev) if v]
            for i, v in nz:
                for m in range(1, (NMm - i) // s_ + 1):
                    E[a][i + m * s_] += v * m
    M1, M2, M3 = E[1], E[2], E[3]
    detect = [n for n in range(2, NMm + 1) if (3 * n**3 - 13 * n**2 + 18 * n - 8) * M1[n] + (12 * n**2 - 120 * n + 212) * M2[n] - 960 * M3[n] == 0]
    pr = [n for n in range(2, NMm + 1) if all(n % d for d in range(2, math.isqrt(n) + 1))]
    res[f"MacMahon expression vanishes exactly at primes <= {NMm}"] = detect == pr
    res["M1 = sigma"] = all(M1[n] == sigma_k(n, 1) for n in range(1, 50))
    # Part B: exotic spheres, image of J, Leech, Monster
    from sympy import bernoulli, factorint, Rational
    ex = []
    for k in range(2, 11):
        B = Rational(bernoulli(2 * k))
        num = abs((4 * B / k).p)
        bp = 2 ** (2 * k - 2) * (2 ** (2 * k - 1) - 1) * num
        ex.append(dict(dim=4 * k - 1, bP=int(bp), bernoulli_numerator_primes=[int(x) for x in factorint(num)]))
    res["bP: 28, 992, 8128, 261632 exotic spheres in dims 7, 11, 15, 19"] = [e["bP"] for e in ex[:4]] == [28, 992, 8128, 261632]
    res["691 divides bP for 23-spheres"] = ex[4]["dim"] == 23 and 691 in ex[4]["bernoulli_numerator_primes"]
    info["exotic"] = ex
    imj = [(4 * k - 1, int((Rational(bernoulli(2 * k)) / (4 * k)).q)) for k in range(1, 9)]
    res["image of J: 24, 240, 504, 480 (stems 3, 7, 11, 15)"] = [v for _, v in imj[:4]] == [24, 240, 504, 480]
    info["imageJ"] = imj
    leech = [(m, Fraction(65520, 691) * (sigma_k(m, 11) - tau[m])) for m in range(2, 6)]
    res["Leech: 196560 vectors of norm 4 from tau(2) and 691"] = leech[0][1] == 196560
    res["Leech: shell counts are integers"] = all(v.denominator == 1 for _, v in leech)
    info["leech_shells"] = [(m, int(v)) for m, v in leech]
    monster = 2**46 * 3**20 * 5**9 * 7**6 * 11**2 * 13**3 * 17 * 19 * 23 * 29 * 31 * 41 * 47 * 59 * 71
    res["Monster order's primes = the 15 supersingular primes"] = sorted(factorint(monster)) == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 41, 47, 59, 71]
    info["monster_order"] = str(monster)
    info["j_first"] = "196884 = 196883 + 1, 21493760 = 21296876 + 196883 + 1"
    res["moonshine: 196884 = 196883 + 1; 21493760 = 21296876 + 196883 + 1"] = 21296876 + 196883 + 1 == 21493760
    # figure r05: mock theta + exotic spheres
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=110)
    ax = axs[0]
    ax.plot([m for m, _ in rat], [r for _, r in rat], "o-", color=AQUA)
    ax.axhline(1, color=MUTED, ls=":")
    ax.set_xlabel("n")
    ax.set_ylabel("coefficient / Ramanujan's formula")
    ax.set_title("R11  Mock theta f(q): 1920 guess vs truth")
    ax = axs[1]
    dims = [e["dim"] for e in ex]
    ax.bar(range(len(dims)), [math.log10(e["bP"]) for e in ex], color=[RED if 691 in e["bernoulli_numerator_primes"] else BLUE for e in ex])
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels([str(d) for d in dims])
    ax.set_xlabel("dimension of the sphere")
    ax.set_ylabel("log10 of bP (exotic spheres)")
    ax.set_title("B01  Exotic spheres; red holds the tau prime 691")
    for i, e in enumerate(ex):
        ax.text(i, math.log10(e["bP"]) + 0.3, ",".join(str(x) for x in e["bernoulli_numerator_primes"] if x > 7) or "", ha="center", color=INK, fontsize=9)
    fig.suptitle("Mock theta asymptotics, and Ramanujan's 691 inside topology", color=INK, x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "r05_mock_exotic.jpg"))
    return dict(passed=res, **info, seconds=round(time.time() - t, 1))


def check_emergence(out, quick, seed=7):
    """U2: random-partition limit shape (Vershik). Boltzmann sampler, distance vs n."""
    t = time.time()
    rng = np.random.default_rng(seed)
    c = math.pi / math.sqrt(6)
    ns = [10, 30, 100, 300, 10**3, 3 * 10**3, 10**4, 10**5, 10**6] + ([] if quick else [10**7])
    reps = 8 if quick else 24
    grid = np.linspace(0.25, 3.0, 300)
    limit = -np.log(1 - np.exp(-c * grid)) / c
    stats = []
    shapes = {}
    for n in ns:
        q = math.exp(-c / math.sqrt(n))
        K = int(math.sqrt(n) * 12 / c) + 10
        k = np.arange(1, K + 1)
        dists = []
        for r in range(reps):
            m = rng.geometric(1 - q ** k) - 1        # multiplicity of part k
            size = int((m * k).sum())
            sc = math.sqrt(max(size, 1))
            # y(x) = (number of parts >= x sqrt n) / sqrt n
            tail = np.cumsum(m[::-1])[::-1]       # parts >= k
            idx = np.clip(np.ceil(grid * sc).astype(int), 1, K) - 1
            y = tail[idx] / sc
            dists.append(float(np.trapezoid(np.abs(y - limit), grid) / np.trapezoid(limit, grid)))
            if r == 0 and n in (10, 100, 10**4, 10**6):
                shapes[n] = y
        stats.append(dict(n=n, rel_area=float(np.mean(dists)), sd=float(np.std(dists))))
    d = np.array([s["rel_area"] for s in stats])
    nn = np.array(ns, float)
    big = nn >= 1000
    slope = float(np.polyfit(np.log(nn[big]), np.log(d[big]), 1)[0])
    onset = next((s["n"] for s in stats if s["rel_area"] < 0.05), None)
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=110)
    ax = axs[0]
    for (n, y), col in zip(shapes.items(), [RED, ORANGE, BLUE, AQUA]):
        ax.step(grid, y, where="post", color=col, lw=1.4, label=f"n = {n:,}")
    ax.plot(grid, limit, color=INK, lw=2.2, ls="--", label="limit curve (Vershik 1996)")
    ax.set_xlim(0.25, 3)
    ax.set_ylim(0, 2.2)
    ax.set_xlabel("part size / sqrt n")
    ax.set_ylabel("number of parts / sqrt n")
    ax.set_title("A shape that exists only for large n")
    ax.legend()
    ax = axs[1]
    ax.errorbar(nn, d, yerr=[s["sd"] for s in stats], fmt="o-", color=BLUE, capsize=3)
    ax.axhline(0.05, color=RED, ls=":", label="5% of the limit")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n (size of the random partition)")
    ax.set_ylabel("relative area between shape and limit")
    ax.set_title(f"Onset near n = {onset:,}; decay ~ n^{slope:.2f}" if onset else f"decay ~ n^{slope:.2f}")
    ax.legend()
    fig.suptitle("U2  Emergence you can measure: when does a random partition take its shape?", color=INK, x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "r06_emergence.jpg"))
    return dict(stats=stats, slope=slope, onset_5pct=onset, reps=reps, seed=seed, seconds=round(time.time() - t, 1))


def _status_fig(out):
    plt = _plt()
    order = ["proven", "proven-cond", "vague", "false", "open"]
    col = {"proven": AQUA, "proven-cond": BLUE, "vague": MUTED, "false": RED, "open": ORANGE}
    areas = []
    for e in RAMANUJAN:
        if e["area"] not in areas:
            areas.append(e["area"])
    fig, ax = plt.subplots(figsize=(15, 7.5), dpi=110)
    for i, a in enumerate(areas):
        items = [e for e in RAMANUJAN if e["area"] == a]
        items.sort(key=lambda e: order.index(e["status"]))
        for j, e in enumerate(items):
            ax.add_patch(plt.Rectangle((j * 1.05, i - 0.4), 1, 0.8, color=col[e["status"]]))
            ax.text(j * 1.05 + 0.5, i, e["id"], ha="center", va="center", color=BG, fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(areas)))
    ax.set_yticklabels(areas)
    ax.set_xlim(-0.2, 8)
    ax.set_ylim(len(areas) - 0.5, -0.5)
    ax.set_xticks([])
    for s in order:
        ax.bar(0, 0, color=col[s], label={"proven-cond": "proven if RH/GRH holds"}.get(s, s))
    ax.legend(loc="lower right", ncol=5)
    n_open = sum(e["status"] == "open" for e in RAMANUJAN)
    ax.set_title(f"Status of {len(RAMANUJAN)} Ramanujan items: {n_open} open, "
                 f"{sum(e['status'] == 'false' for e in RAMANUJAN)} wrong as stated, "
                 f"{sum(e['status'] == 'proven-cond' for e in RAMANUJAN)} hang on RH/GRH")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "r07_status.jpg"))


def _lag_fig(out):
    plt = _plt()
    rows = sorted(LAG, key=lambda r: r[2] - r[1])
    fig, ax = plt.subplots(figsize=(15, 7), dpi=110)
    for i, (name, a, b) in enumerate(rows):
        c = AQUA if "Ramanujan" in name or "Mock" in name else BLUE
        ax.barh(i, b - a - 1, left=1, color=c)
        ax.text((b - a) * 1.08, i, f"{b - a} yr", va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("years from the mathematics to its first use")
    ax.set_title("'Useless' maths and the wait for a use (green: Ramanujan's own)")
    ax.set_xscale("log")
    ax.set_xlim(10, 4000)
    fig.tight_layout()
    _finish(fig, os.path.join(out, "r08_lag.jpg"))


# ===================================================================== run
def run(out, quick=False):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    checks = {}
    checks["partitions"], pe = check_partitions(2 * 10**5 if quick else 10**6, out, quick)
    checks["tau"], tau = check_tau(3000 if quick else 20000, out)
    checks["primes"] = check_primes(out, quick)
    checks["misc"] = check_misc(out, quick, pe, tau)
    checks["emergence"] = check_emergence(out, quick)
    _status_fig(out)
    _lag_fig(out)
    passed = {}
    for k, v in checks.items():
        for name, ok in v.get("passed", {}).items():
            passed[f"{k}: {name}"] = bool(ok)
    data = dict(ramanujan=RAMANUJAN, structures=STRUCTURES, lag=LAG, unexpected=UNEXPECTED, checks=checks,
                passed=passed, n_passed=sum(passed.values()), n_checks=len(passed), quick=quick,
                seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "catalogue.json"), "w") as fh:
        json.dump(data, fh, indent=1, default=lambda o: str(o))
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(f"# Ramanujan checks: {data['n_passed']}/{data['n_checks']} pass\n\n")
        for k, ok in passed.items():
            fh.write(f"- [{'x' if ok else ' '}] {k}\n")
        e = checks["emergence"]
        fh.write(f"\nEmergence: onset (5%) n = {e['onset_5pct']}, decay slope {e['slope']:.3f}\n")
    return data
