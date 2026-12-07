# Lehmer's totient problem: pre-registered checks (written 2026-12-07, before the 10^12 run finished)

Data so far: Carmichael numbers to 10^10 (1547, equal to Pinch's count).
The 10^12 enumeration was running when this file was committed.

Notation for a Carmichael number n: phi = phi(n), lam = lcm(p-1), M = phi/lam,
E = n/phi, u = (n-1)/phi = t/M with t = (n-1)/lam, D = phi/gcd(phi, n-1).
Lehmer number <=> D = 1.

Model M (arithmetic only): t uniform mod M, so P(D | c) = gcd(M, c)/M.
Model M' (arithmetic + size): t uniform among integers in (M, E M), so
P(D | c) = #{multiples of M/gcd(M,c) in (M, E M)} / ((E-1) M).

L1. Every Carmichael n <= 10^12 has D >= 3 (to 10^10 the minimum is 3, at 1729).
L2. max E over Carmichael n <= 10^12 is below 2 (so D = 1 and D = 2 with u >= 2 are impossible in range).
L3. For c in {8, 16, 24, 48, 96, 720, 5040} the observed count of D | c up to 10^12 lies within
    3 Poisson standard deviations of model M' (model M too for c >= 24).
L4. Model M overpredicts D | c for c in {1, 2, 3, 4, 6}; model M' does not overpredict by more than 3 sd.
L5. Sum over Carmichael n <= x of 1/M (the Model M expected number of Lehmer numbers)
    keeps growing between 10^10 and 10^12 (it is ~2.04 at 10^10); i.e. divisibility alone does not
    explain the absence of Lehmer numbers; the size condition E > 2 does.
L6. The 2-part of D exceeds 1 for at least 90% of Carmichael n <= 10^12 (2-adic obstruction dominates).

Outcomes will be reported in docs/research/LEHMER.md whatever they are.
