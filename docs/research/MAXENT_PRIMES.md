# ME1: are the primes a most-ordered, lowest-entropy structure?

Asked 2026-12-08: does plotting the primes give an ordered structure with the highest stability,
the most organised form or the lowest entropy?

**Test.** In exact windows (all primes in [x, x+W), W = 2·10⁷ at 10⁷ and 10⁸ at 10⁹, 10¹¹, 10¹²) the
primes are compared with the *maximum-entropy* sequences that obey the same divisibility rules: given
only "no multiple of a prime ≤ z" and the observed density, the most random sequence possible is an
independent coin flip on each admissible integer (Cramér's model for z = 1, Granville's sieved model
for z ≥ 2). Six random sequences per z. A deterministic reference with the same rules and density
(every k-th integer coprime to 30030) shows what a genuinely ordered sequence looks like.
Statistics per gap, in nats: gap entropy H(g), memory between gaps H(g₂|g₁), and residue memory
H(p₂ mod q | p₁ mod q) for q = 3, 5, 7. Code: `nprime maxent-primes` (nprime/maxent_primes.py,
about 4 minutes); numbers: docs/results/ME1_maxent_primes.json.

| x | primes H(g) | max-ent, z = 1009 | max-ent, z = 1 (Cramér) | ordered reference |
|---|---|---|---|---|
| 10⁷ | 3.0056 | 3.0054 | 3.7885 | 2.0626 |
| 10⁹ | 3.2331 | 3.2330 | 4.0092 | 2.1552 |
| 10¹¹ | 3.4409 | 3.4406 | 4.2121 | 2.1400 |
| 10¹² | 3.5315 | 3.5314 | 4.3004 | 2.1400 |

**Result.** From z ≈ 100 on, every statistic of the primes equals the maximum-entropy value to within
the scatter of the random models (about ±0.0005 nats; largest difference 0.0003). All of the primes'
order is divisibility: excluding multiples of 2 removes 0.78 of Cramér's excess gap entropy, 3
almost all the rest, and 5, 7 the residue memory. Nothing beyond the sieve is visible at the 10⁻⁴-nat
level, except the tiny Lemke Oliver–Soundararajan bias in consecutive residues (well below this
resolution here). The gap entropy also rises with height (3.01 → 3.53 nats from 10⁷ to 10¹²): the
primes become more disordered, not less.

**Answer.** No, in no sense tested. The primes are the *least* ordered sequence that divisibility
allows, not the most. A deterministic sequence obeying the same rules has 1.4 nats per gap less
entropy. The visible patterns in prime plots (Ulam diagonals, spokes mod 6 and 30) are exactly those
divisibility rules. This agrees with the optimal-clock study (Q1, Sec. "Are the primes the optimal
clock?"), where the limit e^(γ−1) turned out to be the signature of a maximum-entropy clock.
