# Record time (v0.1 → v0.2): fixed

**Pass 1.** Proposition 1 re-derived: with r = √(1−p) the Gram matrix is the KMS Toeplitz matrix r^|k−l|, its symbol is the Poisson kernel P_r, and (1/2π)∫P_r ln P_r = −ln(1−r²) = −ln p by the mean-value property of the harmonic function ln|1−rw|². Correct. Independent code (`../physics-checks/record_time_law_and_dilution.py`) reproduces e^E = 40.83 at N = 400, p = 0.1, the continuum law within 3.1%, and the collision-model and echo numbers from `nprime rtime`.

**Errors found and fixed.**
1. *Monotonicity.* The abstract said record time is "non-decreasing under every operation on the system alone". T = e^E − 1 weights every instant equally, so ticks that leave no record dilute it: six perfectly recorded ticks give T = 6, which falls to 3.56 after six idle ticks and 1.53 after twenty, although nothing is erased. What operations on the system cannot change is the set of records and the record time of the history already written; the record count is what only grows. Abstract, Proposition 2, Limitations and Conclusion restated; new result R5 in the code and a test.
2. *Erasure heat.* The paper gave 1.36–6.59 nats as the minimum erasure heat. That is the Shannon entropy of the read-out records. Because the universe is pure, the registers' von Neumann entropy equals the particle's, 0.39–1.39 nats (≤ ln 4), which is the Landauer minimum for a coherent eraser. Both are now given, each with its meaning.
3. *Accuracy figures.* "At most 0.3% (N = 30) and 1.4% (N = 100, 400)" came from a coarse 19-point grid. On 117 values of p the maxima are 0.63% and 1.45%; now stated as 0.7% and 1.5%.
4. *Exactness.* Szegő fixes e^E only to leading order ((N+1)p and 1+Np differ by 1−p). The abstract no longer says "exact".
5. *Wording.* "Minimal back-action of a physical record" → the smallest nudge the integer scheme can represent. P3 restated as a bound by the all-blank probability.

**Pass 2.** The definition is close to existing system–time entanglement work (Boette et al. 2016, 2018 "History states of systems and operators"); the closed-form law and continuum rate appear new to this pass, but a quantum-foundations referee should confirm. Predictions P3–P4 are standard QM and Landauer, as the paper says.

**Open.** A time-weighting under which T itself is monotone; the mixed-strength law has no derivation.
