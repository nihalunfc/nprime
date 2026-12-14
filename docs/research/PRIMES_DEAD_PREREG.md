# Study PD: the primes as a DEAD system (pre-registration)

Pre-registration, written and committed before any code in `nprime/primes_dead.py` was run
(14 December 2026, about 4:00 PM ET). Every prediction below is scored in `PRIMES_DEAD.md`;
misses are reported as misses.

## Question

The sieve of Eratosthenes is a purely local, decentralised rule: each prime p is an agent with
one fixed phase (the residue class 0 mod p) and strikes its own multiples. No agent sees any
other. Do these local rules produce global order (gap statistics, Hardy-Littlewood pair
correlations, the e^{gamma-1} clock), is that order *emergent* in the one-nat sense of study G1,
where in sieve depth does it appear, and how much of the sieve's history can be read back from
the present gaps (retrodiction, as in model B of study DM)?

Sieve depth z: the state after every prime p <= z has struck. Survivors in a window near x are
the z-rough numbers; at z = sqrt(x + W) they are exactly the primes. Main window: x = 10^12,
W = 2 x 10^8 (about 7.2 million primes). Quick run (CI): x = 10^9, W = 10^7.

## Part S: order across sieve depth (window near 10^12)

* S1 (density, theory check). The survivor density divided by Mertens' product prod_{p<=z}(1-1/p)
  equals e^gamma (omega(u) + omega'(u)/ln z), u = ln x / ln z (Buchstab), within 1 % at every
  snapshot. The first snapshot with more than 1 % deviation from 1 lies at u between 2 and 4.
  At u = 2 the ratio is e^gamma/2 = 0.8905 within 1 %.
* S2 (clock). The clock ratio r(z) = exp(-E[S ln S]) of the survivor gaps (S = gap/mean gap)
  is 1 at z = 2, falls with z (non-increasing up to 0.002 noise), never goes below e^{gamma-1},
  and ends in [0.69, 0.73] for the primes near 10^12.
* S3 (pair order). For h in {2, 4, 6, 12, 30, 210}, the pair ratio R_z(h) = #{n, n+h both
  survivors} / (W rho_z^2) equals the truncated singular series
  S_z(h) = prod_{p<=z} (1 - nu_h(p)/p)/(1 - 1/p)^2 within 2 % for every snapshot with z <= 10^4,
  and the primes match the full Hardy-Littlewood S(h) within 3 %.
  S3b: S_z(h)/S(h) > 0.99 for z >= 100 for all six h (pair order is decided by small agents).
* S4 (gap-law order). The entropy deficit Delta(z) of the gap law against a geometric law on
  even gaps with the same mean has its maximum at some z <= 13 and ends in [0.050, 0.065] nats
  for the primes near 10^12.
* S5 (one-nat test). Gaps coded two ways (gap mod 6: 3 symbols; gap size tercile: 3 symbols).
  C_k = k H_1 - H_k minus the same quantity on the shuffled sequence (shuffle null), k = 1..8.
  (a) The one-nat block length k*(z) (first k with C_k >= 1 nat) is <= 3 at z = 5 and does not
      decrease as z grows.
  (b) The primes fail the one-nat test at block length 8 in both codings (C_8 < 1 nat).
  (c) C_8(z) is non-increasing in z for z >= 7 (a deeper sieve dissolves collective order).
  (d) The extrapolated block length at which the primes would reach one nat (1 / per-gap rate,
      mod-6 coding) exceeds 50 gaps.

## Part R: retrodiction (reading the sieve's past from the present gaps)

An observer sees k consecutive gaps (no absolute address). For each prime q <= 97 the phase
p_0 mod q is consistent only with residues r such that r + s_i is not 0 mod q for every prime
offset s_i in the window.

* R1 (legality). Every real window is consistent for every q <= 97 (a theorem; checked).
  Windows built from shuffled gaps are illegal (some q admits no residue) in >= 99 % of cases at
  k = 16.
* R2 (phase recovery). The median window length k_1/2(q) that pins the phase mod q is within
  20 % of the coupon-collector value for uniform independent offsets, for q = 5..97.
* R3 (horizon). The retrodiction horizon q*(k) (largest q such that every prime q' <= q is
  pinned in at least half the windows) is within a factor 1.5 of k / ln k for k = 32..512.
* R4 (history). The share F(k) of composites in the window whose least prime factor (which
  agent struck them) is determined rises with k, lies in [0.80, 0.91] at k = 512, and follows
  F ~ (1 - e^{-gamma}/ln q*(k) - 1/ln x)/(1 - 1/ln x) within 0.05.

## Part M: who makes the order (models near 10^7, three seeds)

Primes, Cramer (coin 1/ln n), Cramer with parity, Granville (sieve by p <= 13, then coin),
Hawkins' random sieve (local agents with random strikes, no fixed phase).

* M1. Only the models with fixed residue agents (primes, Granville) give legal windows
  (100 % for q <= 13); Cramer, Cramer+parity and Hawkins windows of k = 16 are illegal in
  >= 99 % (q <= 13).
* M2. Mutual information of consecutive gaps in the mod-6 coding: primes and Granville are
  within a factor 2 of each other; Cramer, Cramer+parity and Hawkins are within 3 shuffle
  standard deviations of zero.

## Main hypothesis H-PD

The primes' global order (Hardy-Littlewood correlations, the gap-law deficit D, the
e^{gamma-1} clock) is an *aggregate* of independent local agents (CRT), set by the smallest
primes, not an emergent collective: the primes fail the one-nat test at short block lengths.
The deep sieve dissolves order (drives towards maximum entropy) rather than creating it. The
one global effect no single agent makes is the density correction e^gamma/2 at depth sqrt(x),
which comes from the finite range of the integers (a boundary condition), not from an agent.
The sieve's past is recoverable only logarithmically in the observed span.

Prior work to credit: Mertens; Buchstab (omega); Hardy-Littlewood; Granville (1995) and Pintz on
the e^gamma/2 discrepancy; Kerr (2026) for the gap entropy constant D; Lemke Oliver and
Soundararajan (2016) for consecutive-prime biases; Hawkins (1958) random sieve.
