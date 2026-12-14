# Study QD1: the time count of a published quantum-dot clock (pre-registration)

Author: Nihal Vellaramkallingal Sulaiman. Registered 2026-12-14 before any time count was
computed from the traces.

**Experiment and data (not ours).** Wadhia, Meier, Fedele, ..., Mitchison, Erker, Ares,
"Entropic costs of extracting classical ticks from a quantum clock", PRL 135, 200407 (2025),
arXiv:2502.00096. Double quantum dot (states 0, L, R) read by a charge sensor; 30-minute traces
at 9 DQD biases × 4 readout settings. Public traces, state assignments, tick times and fitted
rate matrices `M`: github.com/aspects-quantum/equilibrium-clock-public (MIT-style public code
"for reproducibility"). We use their state assignments (`B-V-K3/states.npy`, dc channel), their
tick lists (`lr_t`, `rl_t`) and their fitted generators `M` as given.

**What was looked at before registering.** The paper's abstract and main text (their precision
measure `S`, the TUR statement `S ≤ ν Σ_tick/2`, and the claim that the jump record keeps
time at equilibrium). One trace's metadata and rate matrix were opened to learn the file
format. No time count, no precision value and no figure data were computed or read.

**Readouts and how N_T is measured.** The process is stationary, so the law of the increment
`R(s+t) − R(s)` at lag `t` does not depend on `s`; we pool all start points `s` of a trace.
`t` is uniform on 60 lags in `(0, T]`; `N_T = exp I(t; ΔR)` by plug-in with Miller–Madow
correction. Readouts: (a) net tick counter `K` (+1 forward, −1 backward tick); (b) jump counter
`A` (number of state changes: the record the sensor writes); (c) relaxation from a known start:
state at lag `t` after a moment the dot entered state 0.

**Predictions, computed only from each trace's fitted `M`** (exact counting statistics of the
Markov model, steady start; Σ per unit time = Schnakenberg entropy production of `M`):

* **QD-H1 (counter law L1).** `N_T(K)` agrees with the model value within 15 % at T = 60 s and
  300 s, in at least 75 % of traces with model `N_T ≥ 1.5`.
* **QD-H2 (ceiling, clockwork entropy).** `N_T(K) ≤ F0 + sqrt(Σ_clock T / 4π)` in every trace
  (upper 95 % bootstrap end compared), F0 = 1.14218.
* **QD-H3 (records need the recorder's entropy, C2‴ / A2).** At the lowest |bias| the jump
  record `A` holds more instants than the clockwork-only ceiling allows
  (`N_T(A) > F0 + sqrt(Σ_clock T/4π)`) — the ceiling is restored only with the sensor's
  entropy (their measured `Σ_sensor`, ~1e9 k_B per tick and up). Predicted: violation of the
  clockwork-only bound at zero bias, no violation of the full bound anywhere.
* **QD-H4 (precision ↔ count).** For a counter, `N_T ≈ sqrt(S T / 2π) + 0.37`, where `S` is the
  precision of the paper (Eq. 4), because `S = J²/2D`. Predicted agreement within 15 % for the
  jump record and the net counter at T = 300 s wherever `N_T ≥ 2`.
* **QD-H5 (relaxation price C1, Lean).** For the state after a known start in 0:
  `ln N_T ≤ D(δ_0 ‖ π) = −ln π_0`, in every trace (no violation beyond the bootstrap error).
