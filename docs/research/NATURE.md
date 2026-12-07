# Phase 7: primes from nature, and primes at work

Nihal Sulaiman, Principal Investigator. First version 6 December 2026; round 2 (literature check, X11–X13, N6 adopted) 7 December 2026.

Code: `nprime nature --out DIR` (nprime/nature.py, about 1 minute, needs 5,000 cached zeta zeros)
and `nprime primeuses --out DIR` (nprime/prime_uses.py, about 5 minutes).
Figures: `docs/figures/nature/n01`–`n15`. Numbers: `docs/results/P7_nature.json`, `docs/results/P7_uses.json`.

## The two questions

**7A.** Many systems in nature are said to "know" the primes: periodical cicadas, crystals,
interfering waves, quantum chaos. If we build a faithful model of each one and read off the
function it really computes, do we get a new way to derive the primes? Where does each one break?

**7B.** nihal's question: if primes have no physical meaning, why find them? So turn it around.
Where does a physical system work *better because it is built from primes*, measured against
non-prime designs of the same size and cost? And is there any prime role in networks, neural
nets, dark energy or particle collisions?

## Short answer

1. **Every natural system we modelled reduces to one of two known mechanisms.** Either it is a
   *periodic* filter (a sieve: cicadas, living clocks, wave interference, crystal Bragg peaks), or
   it is a *spectral* filter (the Riemann zeros acting as resonances: quantum chaos). Nature
   re-implements Eratosthenes (about 240 BC) and Riemann (1859); we found no third mechanism.
2. **Each one has a measured fault line**, a size where it stops working, and the fault lines
   follow simple laws (table below). These laws are our measurements of known effects, not new
   theorems.
3. **The arithmetic lives in exact positions, not statistics.** A random-matrix (GUE) spectrum with
   the same statistics as the zeta zeros recovers nothing (precision 0.26, chance level). Moving the
   true zeros by 10% of their spacing still works (0.94).
4. **Primes do real physical work in engineered systems**: prime-built (LPS Ramanujan) networks,
   acoustic diffusers and telescope masks. In the last two the prime is *essential*: composite sizes
   fail completely. In networks the prime graph is excellent but a random graph is almost as good
   (Friedman's theorem); what the primes add is a proof.
5. **N6** (Bragg-spectral detector, **adopted** by the Principal Investigator on 7 December 2026)
   combines the two mechanisms. With 5,000 zeta zeros it classifies every n < 3,061 correctly, twice
   the range of the zeros alone (n < 1,428). It is a combination of known parts and is labelled as such.
6. **Round 2:** three more places where primes do engineering work (radar Costas arrays, codes on
   prime graphs, 4G/5G Zadoff–Chu signals), and a literature check of every fitted law. One close
   prior was found: Ebrahem (2026) ran the same GUE/Poisson surrogate test as X5 twelve days earlier.

## 7A: natural systems, reverse-engineered

| | System | Function it really computes | Exact up to | Fault law (measured) | Prior work |
|---|---|---|---|---|---|
| X1 | Cicada broods vs predators | meetings Σ gcd(c,k)/k; with every predator period below c this is Pillai's gcd-sum, zero excess iff c is prime | all c, if predators of every period exist | real predators have periods ≤ K (2–5 yr): first false prime = (next prime above K)², e.g. 49 for K = 5 | Goles, Schulz & Markus 2001; Campos et al. 2004; Tanaka et al. 2009 |
| X2 | Living clocks born at silence | sieve of Eratosthenes in time | all n with perfect clocks | jitter σ per tick: first error n* ≈ 2.1 σ^−0.82 (one-tick law 1/(2σ)); error share then plateaus at 12–15% | new model, same sieve |
| X3 | Wave interference (truncated Gauss sums) | divisibility test by trial factor ℓ | depends on pulses M | ghost factors vanish only when M* ≈ 0.81 N^0.27 (N^¼ predicted) | Mehring et al. 2007 (NMR); Gilowski et al. 2008 (cold atoms) |
| X4 | Crystal diffraction (Bragg peaks q ≤ Q) | Hardy's Ramanujan-sum series for φ(n)/n·Λ(n), truncated | n below the next prime's square | first false prime 9, 49, 121, 961, 3721, 10201 for Q = 2, 6, 10, 30, 60, 100 | Hardy 1921; Torquato, Zhang & de Courcy-Ireland 2018 |
| X5 | Quantum-chaos spectrum | explicit formula ψ′(x) from resonances | n ≤ 600 exact with 5,000 zeros | GUE / Poisson / shuffled surrogates: chance level; zero position error tolerated up to ~3% of a spacing | Riemann 1859; Montgomery 1973; Odlyzko 1987; Berry & Keating 1999 |
| X6 | Resonance bandwidth | how many resonances to resolve n ~ x | — | exact separation (precision ≥ 0.99): T* ≈ 4.9 · x^1.00 (Gaussian-taper prediction 4x); ranking only (AUC ≥ 0.90): T ≈ 2.1 · 2πx/ln x | uncertainty principle; Ebrahem 2026 (ranking law, constant 1.03) |
| N6 | Bragg-spectral detector (**adopted**) | [n has no prime factor ≤ Q] × normalised zero sum S_T(n) > ½ | 3,060 with 5,000 zeros (T = 5,448), any Q ≥ 7 | neighbours blur once n ≳ 0.56 T; zeros alone fail at 1,428 ≈ T/4 | combination of Hardy/Torquato and Riemann |

### N6 in one line

N6(n) = [gcd(n, Q#) = 1 or n ≤ Q] × (ψ′_T(n) − 1) · n · 4√π / (T ln n), and n is called prime when N6(n) > ½.

Here ψ′_T(x) = 1 − 2 Σ_γ e^{−4γ²/T²} cos(γ ln x)/√x over zeta zeros γ ≤ T. With the Gaussian taper
each prime power m becomes a bump of height Λ(m)/m · T/(4√π), so a prime scores about 1, a prime power p^k
about 1/k, and other numbers about 0. The periodic half removes everything with a small factor at no
cost; the spectral half needs T to grow in proportion to n.

Status: **adopted** (nihal, 7 December 2026); **empirical**, exact on the stated range. Not new mathematics: it is the explicit formula
with a Gaussian window and a wheel. Its value is as a clean, measurable demonstration of the
two-mechanism picture.

## 7B: where primes do physical work

| | Use | Prime design | Non-prime comparison | Result |
|---|---|---|---|---|
| X7 | Networks (12,180 nodes, degree 6) | LPS Ramanujan graph X^{5,29} on PSL(2,29) | random regular, cubic crystal, small-world, scale-free, cosmic-web proxy | spectral gap 0.260 (random 0.254, crystal 0.012, small-world 0.029, scale-free 0.277, web 0.0002); eigenratio 6.7 vs 161 crystal, 57 small-world, 12,096 web; scale-free has a bigger gap but under attack on hubs keeps 0.23 vs 0.51 |
| X8 | Neural wiring (2,184 neurons, 6 links each) | LPS X^{5,13} | random, small-world, ring-local | accuracy is chance until depth reaches the graph distance from input to read-out, then jumps to 94–99% in one layer (random at 3 layers, prime graph at 4, small-world at 8); local wiring never gets there |
| X9 | Acoustic diffuser | wells n² mod p (Schroeder 1975) | composite N, random depths | prime p: every lobe gets exactly 1/p of the energy at every harmonic below p (Gauss sum |G| = √p); composite N collapses to a flat mirror at harmonics sharing a factor with N; random depths average 0.5 |
| X11 | Radar / sonar frequency hopping | Welch Costas array from a primitive root mod 31 (Welch 1982; Costas 1984) | random permutation, linear chirp | every time–Doppler shift overlaps at most 1 dot (checked for all primes 5–61); random permutations: worst false match 3.9 on average; chirp: 29. Costas arrays are rare at random: 0.05% of permutations at n = 10, 0.005% at n = 12 |
| X12 | Error-correcting codes on graphs | cycle code (bits on edges, parity at vertices) on LPS X^{5,13}, X^{5,29} | random 6-regular graphs, same size and rate 2/3 | minimum distance = girth: 8 and 9 for the prime graphs vs 3 for random; erasure decoding: prime graph recovers every message up to 15% erased, random already fails some at 10% (both collapse by 22.5%) |
| X13 | 4G/5G random access | Zadoff–Chu sequences of prime length (LTE PRACH: N = 839) | composite lengths | prime N: every pair of roots cross-correlates at exactly 1/√N (all 838 roots usable at 839); composite N: worst pair 0.38–0.58 for N < 80; N = 841 = 29²: 0.186 vs 0.035 |
| X10 | Coded-aperture telescope | MURA 61×61 (Gottesman & Fenimore 1989) | squares mod 60, random mask | prime: side-lobes exactly 0, star-field SNR 176; random 17; composite 3.2 |

Prime-graph eigenvalues stay within the Ramanujan bound 2√p (proved by Lubotzky, Phillips & Sarnak
1988 using Deligne's theorem). Random regular graphs are nearly Ramanujan with high probability
(Friedman 2008), so a random graph does almost as well on average; the prime construction is
deterministic and certified. Marcus, Spielman & Srivastava (2013) built bipartite Ramanujan graphs of
every degree without primes. Deep Expander Networks (Prabhu et al., ECCV 2018) already use expander
wiring in neural nets.

## Dark energy, the cosmic web and the LHC

**Dark energy / cosmic web.** No known role for primes. Zeta-function regularisation (ζ(−3) in the
Casimir energy, Elizalde and others) appears in vacuum-energy calculations, but it uses the
analytic continuation, not the primes (see phase 6, K5). Our cosmic-web proxy (points along random
filaments, linked at mean degree 6; *not* a cosmological simulation) is the least stable network
tested: 6% of nodes in the largest piece, eigenratio about 12,000. If anything, the cosmic web is the
opposite of a prime-built expander.

**LHC collisions and particle cascades.** No known role for primes in the physics: cascade
multiplicities follow branching processes (negative-binomial / KNO scaling), with nothing arithmetic.
Primes do work in the *simulation*: Geant4's default random engine since 10.4 is MIXMAX (Savvidy),
which does its arithmetic modulo the Mersenne prime 2^61 − 1, and ROOT's TRandom3 is the Mersenne
Twister (period 2^19937 − 1, a Mersenne prime). That is engineering, not nature.

## Literature check of the fitted laws (round 2)

| Law (ours) | Published | Verdict |
|---|---|---|
| Interference pulses M* ≈ 0.81 N^0.27 | M ~ N^¼ to push ghost factors below 1/√2 (Štefaňák et al.; Mahesh et al. 2008, arXiv:0803.3396) | **agrees**: our exponent 0.27 vs 0.25 from six sizes; known |
| Resonance ranking T ≈ 2.1 · 2πx/ln x (AUC ≥ 0.90) | x/ln x ≈ 0.97 · T/2π, i.e. constant 1.03 (Ebrahem, Research Square preprint, 25 Nov 2026, not peer reviewed) | **same shape**; our constant is twice theirs, as expected from our Gaussian taper e^{−4γ²/T²}, which halves the effective bandwidth. Not new |
| Exact separation T* ≈ 4.9 x | Ebrahem's noise law σ ≈ 0.675 n/(T/2π) implies T ∝ n for a fixed margin | **consistent**; our explicit "every neighbour apart" threshold was not found stated |
| GUE / Poisson / shuffled surrogates fail | Ebrahem 2026: GUE AUC 0.504, Poisson 0.503 at N = 1,000 zeros | **same result, found earlier by Ebrahem**; X5 is a replication |
| Bragg fault at the next prime's square | follows from sieve theory (any sieve by primes ≤ Q) | known |
| Clock sieve n* ≈ 2.1 σ^−0.82 | no prior found. Animal interval timing has a coefficient of variation of about 0.1–0.3 (the scalar property; Gibbon 1977, Wearden) | **ours**; implies a biological clock sieve fails by n ≈ 5–15 |
| Clock error plateau 12–15% | none found | **ours, unexplained** |
| N6 normalisation (prime ≈ 1, p^k ≈ 1/k) | not found stated | ours; built from known parts |

## Unexpected findings (not about primes)

nihal asked to keep anything new and unexpected, even if it has nothing to do with primes.

1. **Emergence switches on at a predictable size.** In X8 the network learns nothing (chance) until
   the number of layers equals the graph distance from input to read-out, then jumps to 97% in one
   layer. The threshold is computable before training (3 hops for random wiring, 4 for the prime
   graph, 7 for small-world, 348 for local wiring; small-world duly switches on at 8 layers). A sharp onset at a size set by the wiring
   diameter is a concrete, testable instance of "at what scale does a new behaviour appear".
   Follow-up study: [ONSET.md](ONSET.md) (closed-form onset depth; the prime graph's one-layer lag is due to
   input placement, not to the graph).
2. **A universal error plateau in drifting clock sieves.** Whatever the jitter σ, once the clock
   sieve breaks, the share of wrong calls settles at about 12–15%. We have no explanation yet.
3. **Stability and robustness are different things.** The scale-free network has the best spectral
   gap but is the most fragile to targeted attack; the prime and random graphs are both stable and
   robust.
4. **Ghost-factor law.** The pulse count needed for clean interference factoring grows like N^0.27,
   slightly faster than the N^¼ usually quoted; a larger sample would settle it.

## Honest novelty statement

Nothing in phase 7 is claimed as new mathematics. After the round-2 search, X5 (surrogate spectra) and
the ranking form of X6 are replications of Ebrahem (2026). The models of X2 and the normalised N6 score are
our own constructions; the fitted laws (n* ≈ 2.1 σ^−0.82, M* ≈ 0.81 N^0.27, T* ≈ 4.9 x) are our
measurements on the ranges stated. Each needs checking against the literature before any
publication claim.

## References

Goles, Schulz & Markus, Complexity 6 (2001); Campos et al., q-bio/0406017 (2004); Tanaka et al., PNAS 106 (2009);
Mehring et al., quant-ph/0609174 (2007); Gilowski et al., arXiv:0709.1424 (2008); Hardy, Proc. Cambridge Phil. Soc. (1921);
Torquato, Zhang & de Courcy-Ireland, arXiv:1802.10498 (2018); Berry & Keating, SIAM Review 41 (1999);
Bender, Brody & Müller, arXiv:1608.03679 (2017); Mussardo, cond-mat/9712010 (1997); Cassettari, Mussardo & Trombettoni,
arXiv:2202.03446 (2023); Lubotzky, Phillips & Sarnak, Combinatorica 8 (1988); Friedman, Mem. AMS (2008);
Marcus, Spielman & Srivastava (2013); Prabhu, Varma & Namboodiri, arXiv:1711.08757 (2018); Schroeder, JASA 57 (1975);
Gottesman & Fenimore, Applied Optics 28 (1989); Savvidy, MIXMAX (2015); Ebrahem, Research Square rs-11849960 (2026);
Mahesh et al., arXiv:0803.3396 (2008); Welch / Costas, Proc. IEEE 72 (1984); Golomb & Taylor, Proc. IEEE 72 (1984);
Chu, IEEE Trans. Inf. Theory 18 (1972); Sipser & Spielman, IEEE Trans. Inf. Theory 42 (1996); Leverrier & Zémor, quantum Tanner codes (2022); Gibbon, Psych. Review 84 (1977).
