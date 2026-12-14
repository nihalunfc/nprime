# Study BH1: counting the instants in black-hole evaporation (pre-registration)

Registered 2026-12-14 (UTC, see the commit time of this file) before any model below was run.
Author: Nihal Vellaramkallingal Sulaiman, Independent Researcher.

Quantity under test: the time count `N_T = exp χ`, with `χ = S(ρ̄) − mean_t S(ρ_t)` the Holevo information
between a uniformly random time `t` and the state `ρ_t` an observer holds (flagship paper *How much time is
there?*, Zenodo 10.5281/zenodo.24982418). All models are small enough to compute exactly (state vectors,
no sampling of measurement outcomes). Verdicts: **works**, **fails**, **partial**, **limit**. Results not
registered here are labelled *post hoc*. Every failure is published.

## Models

* **Unitary evaporation (U).** A black hole of `n` qubits starts in `|0…0⟩`. At step `k = 1…n` the qubits
  still inside are scrambled by a Haar-random unitary, then qubit `k` leaves as radiation. The outside
  observer holds an `n`-slot radiation register; at time `k` it holds `ρ_R(k) = ρ_{1…k} ⊗ |0⟩⟨0|^{⊗(n−k)}`
  (empty slots read vacuum). Times `t ∈ {0,…,n}` uniform. This is Page's model run step by step
  (Page 1993; Hayden and Preskill 2007).
* **Hawking control (H).** The same register, but each emitted qubit is maximally entangled with an
  interior partner and never purified: `ρ_R(k) = (I/2)^{⊗k} ⊗ |0⟩⟨0|^{⊗(n−k)}` (information loss).
* **Local observer (L).** As U, but the observer can only measure slot by slot: `ρ_R(k)` replaced by the
  product of its single-slot marginals.
* **Global (G).** The pure state of hole + radiation, `|ψ_k⟩`, t uniform: the count of the whole system.
* **SYK scrambler (S).** As U, but the scramble at each step is `exp(−i H τ)` with `H` a fresh
  Sachdev–Ye–Kitaev q = 4 Hamiltonian on the `2m` Majoranas of the `m` qubits still inside (J = 1),
  initial state a random product state.
* **Infall timing (B).** In U (and S), one Pauli X ("a thrown-in bit") acts on the last interior qubit just
  before the scramble of step `t_d`, with `t_d` uniform on `{1,…,K}`, K = 4. Question: how many infall
  instants does the radiation `R_k` hold, `χ_B(k) = χ(t_d ; R_k)`?
* **Diary (HP).** Hayden–Preskill check: at step `t_d` the last interior qubit is swapped for one half of a
  Bell pair whose other half stays with a reference; `I(Ref ; R_k)` is tracked.

Sizes: n = 4…12 for U/H/L/G (5 Haar seeds each); n = 10 for B and HP; n = 8 and 10 for S with
τ ∈ {0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10} (3 seeds).

## Hypotheses

* **H1 (Hawking count, exact).** `N_T^H` follows from a closed classical formula (the register is a record
  whose marks are blank half the time); `N_T^H/(n+1)` approaches a constant near 1/4 from above as n grows
  (records law `(N+1)e^{−h(p)/p}` with p = 1/2). Test: formula equals the density-matrix value to 1e-9
  for every n, and `N_T^H/(n+1)` at n = 12 lies in [0.25, 0.40].
* **H2 (unitarity buys instants).** `N_T^U > N_T^H` for every n ≥ 4 and every seed.
* **H3 (the extra instants come after the Page time).** With t restricted to the first half `{0…⌊n/2⌋}`,
  `|χ_U − χ_H| < 0.05` nats for n ≥ 8; restricted to the second half `{⌈n/2⌉…n}`, `χ_U − χ_H > 0.3` nats.
* **H4 (only a global observer sees them).** `|χ_L − χ_H| < 0.05` nats for n ≥ 8.
* **H5 (the whole system is a record).** `N_T^G ≥ 0.95 (n+1)` for n ≥ 6.
* **H6 (the radiation learns *when* something fell in only after the Page time).** In U with n = 10, K = 4:
  `χ_B(k) < 0.1` nats for every k ≤ n/2 − 1, `χ_B(k) ≥ 0.9 ln K` for every k ≥ n/2 + 3, and
  `χ_B(n) ≥ 0.95 ln K`. Hawking control: `χ_B ≡ 0`.
* **H7 (Hayden–Preskill reproduced, code check).** For a diary thrown in after the Page time,
  `I(Ref;R_k) ≥ 2 ln 2 − 0.1` once `k ≥ t_d + 3`; for one thrown in early (t_d = 2), not before
  `k ≥ n/2 − 1`, and by `k = n/2 + 3`.
* **H8 (a physical scrambler is enough, with a threshold).** For SYK with τ ≥ 5 the Page curve is within
  0.15 nats of the Haar curve at every k, and `χ_B(n) ≥ 0.9 ln K`. The full-radiation timing count crosses
  one nat at a scramble time `τ*` between 0.1 and 3; below `τ*` the radiation holds less than one nat of
  infall timing.

## Physical scale (model, not a test)

Hawking quanta are counted two ways: by a counter that keeps only how many quanta arrived (counter law
`N_T ≈ sqrt(N_q/2π)` for Poisson arrivals) and by an ordered register (records law). `N_q ≈ S_BH/c` with
`c = ⟨E⟩/T_H` (≈ 2.7 for black-body quanta). Numbers are given for a solar-mass and a 1e12 kg hole and set
against the horizon area per instant from study R1 (a counter needs ≥ 29.1 nats per first instant,
≥ 116 ℓ_P²). Labelled *model* and *speculative*.

## Prior work (checked before registration)

Page (1993) average subsystem entropy and the Page curve; Hayden and Preskill (2007); Yoshida and Kitaev
(2017) decoding; Penington (2019); island papers Almheiri, Engelhardt, Marolf, Maxfield (2019)
and Almheiri, Hartman, Maldacena, Shaghoulian, Tajdini (2019) replica wormholes; Adami and Ver Steeg
(Holevo capacity of black holes); Ng and van Dam (black holes as clocks, Wigner limits);
Bianchi and Smerlak (2014) moving mirrors. None of these counts the distinguishable instants of the
radiation or the recoverable infall time.
