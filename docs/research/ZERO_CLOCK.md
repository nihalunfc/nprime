# Study Z3: how many instants do the Riemann zeros tell apart?

Write-up with all numbers: https://nihalsulaiman.com/n-prime/zero-clock/ . Pre-registration: [ZEROCLOCK_PREREG.md](ZEROCLOCK_PREREG.md) (committed before the run).
Results: [../results/Z3_zero_clock.json](../results/Z3_zero_clock.json); theory constants: [../results/Z3_theory.json](../results/Z3_theory.json).

Run: `nprime zeroclock --out zeroclock/` (~45 min on 4 cores; zeros downloaded from Odlyzko's tables or recomputed, never stored).

* Clock rate per tick r = N_T/n = exp(-E[S ln S]). Limits: primes e^(γ-1) = 0.6552, GOE 0.8656, **GUE (zeros) 0.912589**, GSE 0.9486, ceiling 1.
* Wigner surmise: r_GUE ≈ (2/√π) e^((γ-1)/2) = 0.91337 (+0.09%), via ψ(2) = 1-γ.
* Forrester–Shen finite-N correction -(1/(6βN²))(s²p)'' gives ln r_N = ln r_∞ + 1/(6βN²) for any p; with Bogomolny's N_eff: ln r(T) = ln r_GUE + Λ/log²(T/2π).
* Measured gain is 42–75% of that term; model C (+c3/N³, c3 = 0.103 fitted on zeros ≤ 1e9) predicts all 7 out-of-sample windows (1e10..1e22) within 2 s.e.
* Own Riemann–Siegel zeros at 1e12 match Odlyzko's table one to one (max difference 3.2e-9).
* First 2,001,052 zeros as one clock: 0.91463; the first 2,001,052 primes: 0.7372.

![ladder](zero-clock/zc1_ladder.png) ![height](zero-clock/zc2_height.png) ![running](zero-clock/zc3_running.png)
