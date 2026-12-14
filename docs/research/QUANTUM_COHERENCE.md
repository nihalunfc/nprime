# Study QC: why quantum coherence buys more instants per nat

Nihal Vellaramkallingal Sulaiman, 14 December 2026. Follows study TT (test TT2), which found that open
quantum systems reach 0.39–0.53 nats of time count per nat of excess entropy against at most 0.08 for
classical chains of the same dimension.

Code `nprime/qcoherence.py`, figures and paper numbers `nprime/qcoherence_figs.py`, tests
`tests/test_qcoherence.py`, results `docs/results/QC_quantum_coherence.json`, paper
`docs/paper/quantum-coherence/` (v1.0, 6 pp).

## Answer in one paragraph

Excess entropy comes in two currencies. For dynamics covariant under the clock's own time translation the
Holevo count splits exactly, `chi_T <= C_r(rho_0) + I_pop`: coherence in the energy basis rotates and can be
read out as time without being spent (share up to 1 as the quality factor grows), while populations are a
classical Markov chain that can only be read out by relaxing. Jumps disperse (Aldous–Shepp), so the best
d-state classical chain holds `ln N_T ≈ ½ ln d` (a counter), while a d-level coherent clock holds `ln d − c*`
(a record). Coherence doubles the logarithm. TT2's advantage is the finite-size form of this.

## Results and status

| Item | Result | Status |
|---|---|---|
| Split theorem | `chi_T <= mean C_r(rho_t) + I_pop <= C_r(rho_0) + I_pop`; `D(rho_0‖σ) = C_r + D(Δrho_0‖σ)` | Proven (covariant GKSL); 0 violations in 600 random covariant and 300 non-covariant generators |
| Quantum ceiling per nat | share → 1 as Q → ∞ (d = 2: 0.65 at Q = 10, 0.94 at 100, 0.99 at 1000) | Proven limit + numerics |
| Classical share | best 0.069 (d = 2), 0.089 (d = 3), 0.112 (d = 4) | Free search |
| Classical ceiling per dimension | equal-rate ladder → ½ ln(d/2π) exactly; free rates ½ ln d − 0.6…0.7 to d = 512 | Conjecture `I_cl <= ½ ln d + O(1)` |
| Harmonic spectrum | Laplacian with weights 1/|k−j| on {0..d−1} has eigenvalues 2H_n for every d | Proven (triangular on polynomials), exact check d ≤ 12 |
| Phase reading, local | strict local maximum for every d; Hessian eigenvalues 1 ± (−1)^n − 2H_n | Proven |
| Phase reading, global | no counterexample, flat d ≤ 256, best states d ≤ 64; free POVM d = 3–6 | Open (conjecture) |
| Best-state loss | c* = 0.605819 ± 0.000005; = min spectral entropy of a unit-time pulse; 1 − ln 2 ≤ c* | Numerical; **no closed form** (failure) |
| Spin chains | removing coherence removes most of the count (see JSON `P7_chains`) | Observation (non-covariant) |
| Hardware | IBM calibration snapshots in `qiskit-ibm-runtime` (PyPI): all qubits above the classical ceiling per nat | Low-risk consistency test |

## Failures and limits (published on purpose)

1. No closed form for c*; nine candidate constants excluded, integer-relation hits are spurious.
2. Global optimality of the phase reading not proven. Reason it is hard: it is the p → 2 edge of the
   Hardy–Littlewood majorant problem, which fails for every non-even p in general (Mockenhaupt–Schlag);
   the even-integer (Rényi) version is easy and holds.
3. Classical ceiling only conjectured; proven for equal-rate ladders.
4. Split bound proven only for covariant dynamics.
5. Hardware: model with calibrated T1, T2 and P(1|0), not raw Ramsey time series; no raw quantum-hardware
   time series was reachable from the cloud environment (many hosts blocked).

## Prior art

Woods, Silva, Pütz, Stupar, Renner, PRX Quantum 3, 010319 (2022): clock accuracy ≤ d classically, ~d² quantum
(our ½ ln d vs ln d is the time-count counterpart). Aldous–Shepp (1987): phase-type CV² ≥ 1/k.
Baumgratz–Cramer–Plenio (2014): relative entropy of coherence. Hirschman/Beckner entropic uncertainty;
Slepian–Pollak concentration problem. The 2H_n spectrum of the 1/|k−j| Laplacian and the entropic
time-limited-pulse characterisation of c* were not found in the literature searched (web search,
14 Dec 2026); treat as new until an expert says otherwise.
