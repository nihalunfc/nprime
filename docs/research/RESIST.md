# Phase 7C: why the primes resist a single useful formula

**Nihal Sulaiman, Principal Investigator.** First draft, 7 December 2026. Code: [`nprime/resist.py`](../../nprime/resist.py). Run `nprime resist --out resist/` (about 3.5 minutes on 4 cores; `--quick` about 1 minute). All numbers: [`docs/results/P7_resist.json`](../results/P7_resist.json). Figures: [`docs/figures/resist/`](../figures/resist/).

The question (from the PI, 7 Dec 2026): *why has nobody been able to "crack" the primes with a single equation, and why is it so hard?* The PI asked for logic, not for an improbable idea propped up by hand-picked support. So this study starts by making the question precise, then lists only what is **proven**, what is **exact** computation, and what is **open**, and keeps them apart.

Labels: **Proven** (a published theorem), **Exact** (computed here with no error over the stated range), **Empirical** (measured on a sample), **Open** (nobody knows), **Conjecture** (widely believed, unproven).

## 1. The question, made precise

"A single equation for the primes" already exists, many times over (section 2). Every one is useless, for one of two reasons: it costs more to evaluate than simply sieving, or its constant already contains the primes. So the real question is:

> Is there a **useful** formula: one that outputs the n-th prime (or π(x), or any prime of k digits) using work that grows like a power of the number of digits (log n)ᶜ, from a description that is much shorter than the primes it produces?

That question is **open**. No theorem says such a formula cannot exist. What *is* proven is a set of walls that every simple kind of formula hits, and what is *measured* is how random-looking the primes are. Sections 3–8 go through them.

An important logical point first. The primes are **not** random in the information sense: a sieve is a program of a few lines, so the whole infinite list has a tiny description (low Kolmogorov complexity). The obstacle is therefore not missing information but **time**: every known way to unpack that short description costs a power of x, not a power of log x. "Primes look random" means *random to every fast test we know*, which is exactly the meaning of pseudo-randomness in computer science.

## 2. Exact formulas exist, and each one fails usefully

| Formula | What it does | Why it is useless | Status |
|---|---|---|---|
| Wilson (1770, Lagrange proof) | n > 1 is prime ⇔ (n−1)! ≡ −1 (mod n) | (n−1)! has about n log n digits; slower than trial division | Proven |
| Willans (1964) | p_n = 1 + Σ_{i≤2ⁿ} ⌊(n / Σ_{j≤i} ⌊cos²(π((j−1)!+1)/j)⌋)^{1/n}⌋ | Wilson inside a counting sum: 2ⁿ factorials for the n-th prime (figure r05, left) | Proven, useless |
| Mills (1947) | ⌊A^{3ⁿ}⌋ is prime for all n, A ≈ 1.3063778838 (if RH) | gives only a thin subsequence; A is computed *from* the primes; the 20th Mills prime needs more than 10⁹ digits of A (Exact, r05 right) | Proven, circular |
| Wright (1951) | a tower of powers of 2 with a constant α | same as Mills, worse growth | Proven, circular |
| Fridman et al. (2019), N4 (ours) | a constant whose digits decode every prime | the constant is the list in disguise: N4 stores 3.04 M digits for the 1.27 M primes below 2×10⁷; writing them out takes 8.68 M; the gap entropy limit is about 1.6 M (Exact, r05) | Proven, circular |
| Jones–Sato–Wada–Wiens (1976) | a polynomial in 26 variables, degree 25, whose positive values over non-negative integers are exactly the primes | it is a disguised proof-checker (14 equations ⇔ "k+2 is prime"); 200,000 random inputs: **0** positive values, at most 5 of 14 equations satisfied (Exact, r06) | Proven, useless |
| Matiyasevich (1977) | the same in 10 variables, degree about 1.6 × 10⁴⁵ | same | Proven, useless |

The pattern: an exact formula either **hides a primality test** (Wilson, Willans, Jones et al.) or **hides the list** (Mills, Wright, Fridman, N4). Neither is cheaper than the sieve. This is the circularity our N4 shares (see CANDIDATES.md).

## 3. Primes are defined by absence (figure r01)

A prime is a number that does **not** appear as a product a × b with a, b ≥ 2. Every formula that builds numbers by multiplying produces composites; to land on primes you must exclude every product, which is a statement about *all* smaller numbers at once. That is why the natural "formula" is a sieve (a process of elimination) and not an expression.

## 4. Addition and multiplication barely talk (figures r02, r03)

We count n, n+1, n+2, … with **addition**, but primality is a **multiplication** fact. Liouville's λ(n) = (−1)^{number of prime factors} measures one bit of the factorisation.

- **Multiplying is perfectly predictable** (Proven): λ(kn) = λ(k)λ(n), so λ(n)λ(2n) = −1 for every n. Exact for n ≤ 5×10⁶.
- **Adding scrambles it** (Exact, Conjecture): for N = 10⁷, the average of λ(n)λ(n+h) for every shift h = 1…30 lies between −0.0007 and +0.0007, the same size as for fair coin flips (2/√N = 0.00063). One of 30 shifts sits just outside 2σ, which chance predicts (about 1.4 expected).
  - The statement that these averages tend to 0 is **Chowla's conjecture** (open). Proven pieces: Matomäki–Radziwiłł (2016) for short intervals, Tao (2016) for the logarithmic two-point case, Tao–Teräväinen (2018–19) for odd numbers of points.
  - **Sarnak's conjecture** (2010, open) says μ(n) is uncorrelated with every "simple" (zero-entropy) sequence. If true, then *no low-complexity deterministic sequence can even predict the sign pattern of the factorisations*, which is a precise form of "no simple formula".
- **The Mertens walk** M(x) = Σ_{n≤x} μ(n) behaves like a coin walk (r03). Max |M(x)|/√x for 100 ≤ x ≤ 10⁷ is 0.567 (at x = 199). **RH is equivalent to** M(x) = O(x^{1/2+ε}) (Proven equivalence, Littlewood 1912); RH itself is open. The stronger |M(x)| < √x (Mertens' conjecture) is **false** (Odlyzko–te Riele 1985), a warning against reading patterns from small ranges.
- Liouville's walk L(x) stayed ≤ 0 for every 2 ≤ x ≤ 10⁷ here (Exact). That is Pólya's conjecture, which is **false**: L first turns positive at 906,150,257 (Tanaka 1980). Same warning.

## 5. Every polynomial must fail (figure r04)

**Proven (Goldbach 1752, in a letter to Euler).** If f is a non-constant integer polynomial and f(n) = m > 1, then m divides f(n + km) for every k, because f(n + km) ≡ f(n) (mod m). So f takes composite values infinitely often. The same holds for polynomials in several variables (fix all variables but one; each restriction would have to be constant).

Euler's n² + n + 41 (Exact, n ≤ 120): 18 composites, the first at n = 40, and every one lies on a periodic "divisor stripe" (p divides f(n) for n in two residue classes mod p). The best a polynomial can do is make small primes miss it (our N1/N5), which raises the Bateman–Horn constant but never changes the 1/ln n decay.

Also proven: the primes are not a **regular** or **context-free** language in any base (Hartmanis–Shank 1968), so no finite automaton or simple grammar recognises them; and primality is not computable by constant-depth circuits with MOD-p gates, AC⁰[p] (Allender–Saks–Shparlinski 2001). These are rare *unconditional* lower bounds: they rule out the simplest formula shapes, not all.

## 6. Random, but not that random (figures r07, r10)

Cramér's model (1936): treat each n as "prime" with probability 1/ln n, independently. Exact comparison on [10⁹, 10⁹ + 2×10⁷] (964,787 primes):

| | real primes | Cramér | Granville-style (random, coprime to 30) |
|---|---:|---:|---:|
| odd gaps | 0% | 51.2% | 0% |
| twin pairs (gap 2) | 61,528 | 44,609 | 65,794 |
| total-variation distance of the gap histogram from the real one | 0 | 0.493 | 0.023 |
| gap 6 / gap 4 ratio | 1.79 | 1.0 | 1.75 |

- Pure randomness is wrong at the small primes; once 2, 3 and 5 are removed, a random model fits the gaps closely. The 6.9% twin overshoot of the mod-30 model is what Hardy–Littlewood predicts (its constant 2·(3/4)·(15/16) = 1.406 vs the true 2C₂ = 1.320, ratio 1.065). **Consistency check, not a new result.**
- Maier (1985, Proven) showed even the refined picture must fail in some short intervals: the primes are more irregular than Cramér's model at scale (log x)^λ.
- Consecutive primes "remember" each other's last digit (r10, Exact below 10⁸): a repeat (1→1, 3→3, …) happens 17.2% of the time instead of 25%; 9→1 happens 33.1%. Explained by Lemke Oliver–Soundararajan (2016, conjectural derivation from Hardy–Littlewood). Also in fig24.

Summary: the primes are **structured at the small primes, random-looking beyond them**. A formula would have to capture the random-looking part, and that part is exactly what the zeta zeros encode (proposal H5, N2): one wave per zero, infinitely many waves, with spacings that follow random-matrix statistics (Montgomery 1973, Odlyzko). Riemann's exact formula *is* a single formula for π(x); it needs infinitely many zeros, and each zero is itself only computed numerically.

## 7. The parity problem: a proven wall for sieves (figure r08)

Sieve methods only use counts of the form "how many elements are divisible by d" for small d. Selberg (1949 onwards) showed this information **cannot distinguish** numbers with an odd number of prime factors from numbers with an even number.

Exact demonstration, n ≤ 10⁷: set A (λ = −1, 5,000,421 numbers) and set B (λ = +1, 4,999,579). For every d ≤ 100, d × (share divisible by d) is within 0.0031 of 1 for both sets, and the two never differ by more than 0.0062. Yet **A contains all 664,579 primes and B contains none.** A method that sees only these counts cannot prove a lower bound for primes.

This is why sieves prove "almost-primes" (Chen 1973: p + 2 has at most two prime factors) but not twin primes. Breaking parity needs outside information, as in Friedlander–Iwaniec (1998, x² + y⁴) and Heath-Brown (2001, x³ + 2y³). Zhang (2013) and Maynard (2013) bounded prime gaps by working around it, not through it.

## 8. Easy to test, hard to split: what encryption actually uses (figure r09)

These are two different problems, and only one is hard:

- **Is n prime?** Fast. Proven in polynomial time (Agrawal–Kayal–Saxena 2002); in practice Miller–Rabin. Exact timings here: a 1,000-digit number in 0.039 s; a 309-digit prime (half of a 2048-bit RSA key) in about 0.002 s.
- **What are the factors of n = p·q?** Slow. Here (one core, SymPy) a 46-digit product took about 9 s and time roughly multiplied by 10 every 6–8 digits. Record: RSA-250 (250 digits) took about 2,700 core-years (2020). The best classical method (number field sieve) costs exp(c (ln n)^{1/3} (ln ln n)^{2/3}). **Factoring being hard is not proven**; it is an assumption, and Shor's quantum algorithm (1994) factors in polynomial time on a large enough quantum computer.
- **A fast formula for p_n would not, by any known argument, break RSA.** Knowing where the primes are does not tell you which two of them multiply to a given n.
- **But structured primes do break RSA.** When key generators produced primes from a formula, keys fell: ROCA (Infineon, CVE-2017-15361, Nemec et al. 2017) used primes of the form k·M + (65537^a mod M), and the structure let attackers factor 1024- and 2048-bit keys. In 2012, poor randomness made many internet keys share primes (Lenstra et al.; Heninger et al.). Encryption depends on primes being *chosen at random*, and on there being so many of them (π(2²⁰⁴⁸) ≈ 10⁶¹⁴) that guessing is hopeless.

## 9. Computing primes exactly: where the frontier is (figure r11)

| Task | Best known | Status |
|---|---|---|
| π(x) exactly | about x^{2/3} combinatorial (Meissel–Lehmer–Lagarias–Miller–Odlyzko); x^{1/2+ε} analytic (Lagarias–Odlyzko 1987), and elementary Õ(√x) (Hirsch–Kessler–Mendlovic 2022) | Proven upper bounds |
| our measured Lucy method | 5.7 s at 10¹³, 38 s at 10¹⁴ (x^{3/4}) | Exact |
| find a k-digit prime **deterministically** | about 10^{k/2}: the "square-root barrier" (Polymath4, 2009–10) | **Open** whether poly(k) is possible |
| find a k-digit prime, same answer every run, using randomness | polynomial time for infinitely many k (Chen–Lu–Oliveira–Ren–Santhanam, FOCS 2023) | Proven |
| any formula for p_n or π(x) in poly(log x) time | none known; no proof it is impossible | **Open** |

The last row is the honest answer to the PI's question. Proving "no fast formula exists" would be a lower bound on computation, and unconditional lower bounds of that strength are among the hardest open problems in computer science (barriers: relativisation, natural proofs, Razborov–Rudich 1997). So both directions are blocked: we cannot find a fast formula, and we cannot prove there is none.

## 10. Why it is hard, in one paragraph

A prime is defined by the absence of a multiplicative structure, and we index numbers additively. The two operations are almost independent (Chowla, Sarnak; measured in r02), so the multiplicative facts about n+1 cannot be read off from those of n. Everything simple fails for a proven reason (polynomials: Goldbach; automata: Hartmanis–Shank; sieves: parity; weak circuits: Allender–Saks–Shparlinski). Every exact formula either hides a primality test or hides the list. What remains looks random to every fast test we know, and the size of that randomness is controlled by the zeta zeros (RH). Whether a fast formula exists is open; proving it impossible is a lower-bound problem of the P vs NP family.

## 11. What this means for N Prime

- New candidate equations should be judged on **cost and description length**, not just on being exact (an exact formula is easy; N4 is exact). NPB-1 already caps formula size; a future task should cap **evaluation time** too.
- The most promising non-circular target is narrow and testable: beat the **square-root barrier** for some explicit family of k-digit numbers, or reduce the zeros needed by N2 for a given accuracy.
- Avoid the trap the PI named: no "improbable idea plus selected support". Every candidate is pre-registered with a falsifiable metric on held-out ranges (NPB-1).

## Unexpected or notable findings

Nothing contradicts the literature. Worth flagging:

1. The mod-30 random model overshoots twins by 6.9%, matching the 6.5% that the Hardy–Littlewood constants predict: a clean, school-level check that the twin constant is "random model + small-prime corrections".
2. The Jones et al. polynomial never satisfies more than 5 of its 14 hidden equations on 200,000 random small inputs, and at most 1 on inputs up to 1,000: a vivid measure of how far a "single formula" can be from usable.
3. Non-prime: the shift-vs-scale contrast of λ(n) (r02) is a clean demonstration of the independence of addition and multiplication that could be used in teaching outside number theory (e.g. as a test sequence for random-number-generator audits).

## References

Allender, Saks, Shparlinski, *A lower bound for primality*, JCSS 62 (2001). Agrawal, Kayal, Saxena, *PRIMES is in P*, Ann. Math. 160 (2004). Chen, Lu, Oliveira, Ren, Santhanam, *Polynomial-time pseudodeterministic construction of primes*, FOCS 2023, [arXiv:2305.15140](https://arxiv.org/abs/2305.15140). Cramér, Acta Arith. 2 (1936). Friedlander, Iwaniec, Ann. Math. 148 (1998). Hartmanis, Shank, *On the recognition of primes by automata*, J. ACM 15 (1968). Hirsch, Kessler, Mendlovic, *Computing π(N): an elementary approach in Õ(√N) time*, [arXiv:2212.09857](https://arxiv.org/abs/2212.09857). Jones, Sato, Wada, Wiens, *Diophantine representation of the set of prime numbers*, Amer. Math. Monthly 83 (1976). Lagarias, Odlyzko, J. Algorithms 8 (1987). Lemke Oliver, Soundararajan, PNAS 113 (2016). Maier, Michigan Math. J. 32 (1985). Matomäki, Radziwiłł, Ann. Math. 183 (2016). Mills, Bull. AMS 53 (1947). Nemec et al., *The return of Coppersmith's attack (ROCA)*, CCS 2017, [project page](https://crocs.fi.muni.cz/public/papers/rsa_ccs17). Odlyzko, te Riele, J. reine angew. Math. 357 (1985). Polymath4, *Deterministic methods to find primes*, Math. Comp. 81 (2012), [arXiv:1009.3956](https://arxiv.org/abs/1009.3956). Razborov, Rudich, *Natural proofs*, JCSS 55 (1997). Sarnak, *Three lectures on the Möbius function* (2010). Tao, Forum Math. Pi 4 (2016). Willans, Math. Gazette 48 (1964). Wright, Amer. Math. Monthly 58 (1951).
