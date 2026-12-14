# Study PD: the primes as a DEAD system

Nihal Vellaramkallingal Sulaiman, 14 December 2026. Pre-registration:
[PRIMES_DEAD_PREREG.md](PRIMES_DEAD_PREREG.md) (committed before any code ran). Code:
`nprime primes-dead --out DIR` (`nprime/primes_dead.py`, about 15 min on one core; `--quick` 45 s),
figures `nprime/primes_dead_figs.py`, paper inputs `nprime/paper_primes_dead.py`, tests
`tests/test_primes_dead.py`, numbers `docs/results/PD_primes_dead.json`, paper
`docs/paper/primes-dead/` (Draft v1.0, 6 pp). Independent check: `docs/research/primes_dead_check/`.

## Question

The sieve of Eratosthenes is a society of local agents. Each prime p holds one fixed phase (the
class 0 mod p) and strikes its own multiples; no agent reads any other. Does this decentralised
rule make global order, is that order emergent (one nat beyond the shuffled parts, study G1),
where in sieve depth z does it appear, and how much of the sieve's history can the present gaps
give back? Window: 2 x 10^8 integers above 10^12 (7,237,499 primes), followed through every depth
from z = 2 to z = sqrt(x); check run at 10^9.

## Results (10 of 15 registered predictions passed)

| Measure | Result |
|---|---|
| Pair order R_z(h), h = 2..210 | equals the truncated singular series (product of independent agents, CRT) within 0.08 % at every depth; primes = Hardy-Littlewood within 0.16 %; settled by z ~ 100 |
| Gap-law deficit vs geometric | largest at z = 3 (0.2616 nats), falls at every later depth to 0.0576 nats for the primes (Kerr's limit D = 0.0696) |
| Clock ratio e^{-E[S ln S]} | 1 at z = 2, falls monotonically to 0.7090, never below e^{gamma-1} |
| Density / Mertens | follows Buchstab's e^gamma omega(u) within 0.01 %; 0.8905 = e^gamma/2 at depth sqrt x. Boundary effect (finite range of the integers), made by no agent |
| One-nat test, gaps mod 6 | primes PASS at block length 5 (C_8 = 2.31 nats); registered as a fail |
| ... same, agent 3's phases shuffled first | 2.082 nats = exact formula (k/2 - 1 + 2^-k) ln 2 for one independent agent read through differences |
| Genuine sequential excess | 0.230 nats at k = 8 (0.292 at 10^9): the Lemke Oliver-Soundararajan bias, shrinking with height |
| Residues of the primes themselves | 0.026 nats over 8 steps mod 6; 0.151 nats over 4 steps mod 30 |
| One-nat test, gap size terciles | C_8 = 0.0034 nats: fails |
| Legality | every real window legal; 99.9 % of shuffled 16-gap windows impossible under the sieve |
| Reading agent phases | 0.87-1.00 of the coupon-collector time (consecutive primes avoid repeating residues); horizon q*(512) = 97, within 1.5x of k/ln k |
| History (which agent struck each composite) | 8 gaps: 75.4 %; 512 gaps: 91.2 % = the ceiling 0.913 for agents q <= 97 |
| Models near 10^7 | consecutive-gap MI mod 6: primes 0.2163, Granville (fixed phases p <= 13, then coins) 0.2166; Cramer, Cramer+parity, Hawkins: 0 (within 1 sd); only fixed-phase models give legal windows |

## Registered predictions

| # | Verdict | Note |
|---|---|---|
| S1 density | **miss** | the registered formula carried a derivative term omega'(u)/ln z (worst deviation 3.7 %); plain e^gamma omega(u) holds within 0.01 %, first >1 % deviation at u = 2.19, e^gamma/2 at u = 2 |
| S2 clock | pass | 1 -> 0.7090, monotone |
| S3 pair order | pass | 0.08 % / 0.16 % |
| S3b settled early | pass | S_z/S > 0.99 for z >= 100 |
| S4 gap-law deficit | pass | max at z = 3, final 0.0576 |
| S5a one-nat length non-decreasing | **miss** | z = 2 (all gaps equal) never reaches one nat, so k* falls from infinity to 3 at z = 3; from z = 3 on it is non-decreasing (3, 3, 4, ..., 5) |
| S5b primes fail one nat at k = 8 | **miss** | pass in mod-6 coding (2.31 nats), explained by differencing one agent |
| S5c C_8 non-increasing in z | pass | 5.00 -> 2.31 |
| S5d k* > 50 | **miss** | k* = 5 |
| R1 legality | pass | 99.9 % of shuffled windows illegal |
| R2 coupon collector within 20 % | pass | 0.87-1.00 |
| R3 horizon ~ k/ln k | pass | ratios 1.18-1.41 |
| R4 history | **miss** | F(512) = 0.912 just above the registered 0.91; the closed form undercounted by up to 0.12 |
| M1 legality by model | pass | |
| M2 who makes mod-6 order | pass | Granville = primes, coins and Hawkins null |

## Verdict

Decentralised: yes, by construction. Self-determining: yes in a strict sense; every present is a
legal output of the local rules and names its makers, small agents first. Evolving: in sieve
depth, but towards maximum entropy; the first agents make the order and later ones dissolve it.
Adaptive: no (fixed rules). The global order of the primes is an aggregate of independent agents,
not an emergent collective: the one-nat pass in gap coding is one agent read through differences,
and against a null that shuffles the agents it does not reach one nat at short block lengths. The
one global effect no agent makes, e^gamma/2, comes from a boundary (the finite range).

Unexpected finding for the one-nat test itself: shuffling derived parts (differences of shared
neighbours) manufactures collective information. The null must shuffle the independent units.

## Double-check

`docs/research/primes_dead_check/check.py` recomputes the final-depth numbers on 723,063 primes
from gmpy2.next_prime, with Counter-on-tuples entropies and sklearn mutual information
(`check_1e12.json`): clock 0.7089 vs 0.7090, deficit 0.0579 vs 0.0576, C_k mod 3 agree to 0.002,
residues mod 30 to 0.0001, pair ratios / HL = 1.003, 0.997, 1.001. Every determined least prime
factor in part R was verified against the true factorisation (0 wrong).

Prior work credited: Mertens; Buchstab (1937); Hardy-Littlewood (1923); Granville (1995);
Hawkins (1958); Lemke Oliver and Soundararajan (2016); J. C. Kerr (2026) for D.
