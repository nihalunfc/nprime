# Study BC1: a better clock from the time-count theory (results)

Author: Nihal Vellaramkallingal Sulaiman, Independent Researcher. 14 December 2026.
Pre-registration: `BETTER_CLOCK_PREREG.md` (commit 7d2ca55, 20:04 UTC, before any computation; amendment A1
7cda136 and A2 1176797, both before the computations they affect). Results:
`docs/results/BC1_better_clock_sim.json`, `BC1_better_clock_data.json`, `BC1_couplings.json`, checks
`BC1_check_dt_*.json`. Code: `nprime/better_clock.py`, `better_clock_data.py`, `better_clock_figs.py`.

Reproduce: `python -m nprime.better_clock --out DIR --couplings docs/results/BC1_couplings.json` (about 35 min on
4 cores; without `--couplings` the coupling optimisation runs first, about 15 min more), then
`python -m nprime.better_clock_data --out DIR` (2 min, downloads the AllanTools records from GitHub).

## Short answer

Yes, the theory designs a clock that holds far more instants per nat than its classical counting price
allows, and the exact computation confirms it. (The sharp form of that ceiling, C2′, is known to fail by up to
0.06 near equilibrium, study CP; the excess here is 24 instants.) A ring of 16 quantum sites carrying one excitation, with tuned
couplings and a single dissipative "tick" link, tells apart **34.9 instants for 1,161 nats, where the counting
ceiling allows 10.75** (share of the ceiling 12.3; the best classical ring of the same size uses 0.83). With a
budget of 2,000 nats and 32 sites it holds about 80 instants against a ceiling of 13.8. The making price of a
classical clock, about 4π N_T² nats, would be 15,300 nats for 34.9 instants: the tuned ring pays 13 times less.

The clock type is **not new**: coherent ring clocks with one dissipative link are the design of Meier,
Minoguchi, Sundelin, Apollaro, Erker, Gasparinetti and Huber (Nature Physics, 2025), who showed that their
precision grows exponentially with entropy per tick. What this study adds is the time count as the score,
the classical ceiling it breaks, a rule for how much entropy to spend per tick, and pre-registered failures.

Seven of eleven registered predictions failed in their registered form, most of them because the two
coupling families chosen in advance are bad clocks. Every failure is listed below.

## Verdicts

Primary = as registered (Krawtchouk couplings for H1–H6). Secondary = the tuned family added in amendment A1
before any time count was computed, with unchanged thresholds.

| | Prediction | Registered (Krawtchouk) | Tuned couplings (A1) |
|---|---|---|---|
| H1 | Coherent clock uses ≥ 2× the ceiling; classical ≤ 1 | **fails** (share 0.10) | **works**: share 12.3, N_T 34.9 vs ceiling 10.75; classical 0.83 |
| H2 | Precision grows as d^a, 0.7 ≤ a ≤ 1.6 | **fails**: R 0.57, 0.042, 4.5e−6, 3e−13 at d = 8…64 | descriptive only: R 35, 91, 154, 222 at d = 8, 16, 24, 32, a = 1.33 |
| H3 | Best entropy per tick is interior and does not fall with size; classical best at smallest σ | **fails** | **works**: σ* = 8, 8, 11 nats (d = 8, 16, 32); classical best at 0.25 nats |
| H4 | Share falls monotonically with dephasing, < 1 at κ = 3 | **fails**: dephasing *raises* it (0.10 → 0.35) | **works**: 12.3 → 1.42 (κ = 0.01) → 0.69 → 0.47 → 0.43 → 0.43 → 0.43 |
| H5 | Full-state reading ≥ 3× the counter over 5 ticks; < 1.3× late | **fails** (1.57) | **fails**: 1.96× early; late 1.05× (that half holds) |
| H6 | Count exponent ≥ 0.8 early, 0.4–0.6 late; law within 15 % | **fails** (exponents 0.09–0.32) | **fails narrowly**: early 0.81, 0.82, 0.81, **0.79**; late 0.52–0.54; law ratio 0.991 |
| H7 | Uniform couplings worse than Krawtchouk (d = 32) | **fails**: uniform 0.10 vs Krawtchouk 4.5e−6 | — |
| D1 | Steered OCXO+caesium beats both and is forecast within 25 % | **fails**: 0.86× the caesium alone; forecast off by 41 % | |
| D2 | Steered OCXO+GPS beats both | **works**: 1.75× the better part | |
| D3 | Real clocks: exponent 0.8–1.1 under white phase noise, 0.35–0.65 under white frequency noise | **partial**: linear half works (caesium 0.86–1.00, GPS 0.89–0.94); no white-frequency window found, so the square-root half is untested | |
| D4 | Steering raises instants per nat over caesium alone | **fails**: share 0.45 vs 0.64 | |

## What was learned

1. **The classical ring stays below the counting price; a coherent escapement exceeds it.** The sharp form
   C2′ (`N_T ≤ F0 + sqrt(Σ/4π)`) is already known to fail for classical counters near equilibrium, by up to
   0.06 at Σ = 0 (study CP, `CEILING_PROOF.md`), so the classical ring's 0.83 is "below the C2′ expression",
   not support for it. The square-root price is a theorem only in the Gaussian class (TUR); the ring is not claimed to be in it.
   (Its Σ here is counted from a fresh start and includes the Shannon entropy of (K, state), so the share is
   not directly comparable with the 0.68 of studies TS/TT, which use steady-start Schnakenberg production.)
   The coherent clock exceeds the expression by 24 instants (34.9 against 10.75), far beyond the equilibrium
   excess, as C2″ already said for resonators. The coherent clock is the quantum counterpart of a high-Q pendulum: dissipation only at the
   escapement.
2. **Design matters more than coherence.** The two couplings registered in advance give precision below 1.
   Perfect-state-transfer (Krawtchouk) chains have eigenstates with binomially small weight on the tick site,
   so part of the excitation stays dark for very long times, and the dark tail gets worse with size.
   Uniform chains reflect most of the excitation at the tick link. Couplings that rise slowly from the start
   and sharply towards the tick link (impedance matching) give precision 35–222, growing about as d^1.33.
3. **Spend 8–11 nats per tick, no more and no less.** At a fixed entropy budget the classical clock wants
   ticks as cheap as possible (its precision per tick is at most σ/2). The coherent clock's precision saturates
   at its size limit once backward ticks are rare (e^−σ small), so extra entropy per tick only buys fewer ticks.
   Below about 3 nats per tick the coherent clock is no better than a classical one.
4. **Coherence is the resource.** A dephasing rate of 1 % of the hopping rate already cuts the share from 12.3
   to 1.4, and 3 % puts it below the classical ceiling. (Dephasing is counted at zero entropy here, which
   favours the quantum clock.)
5. **Reading the whole state helps early, not late.** The position of the excitation inside a tick doubles
   the count over the first five ticks (registered 3×: failed) and adds 5 % after 300 ticks. Long runs are
   ruled by accumulated jitter, and then the counter law `N_T ≈ F0 + sqrt(nR/2π)` holds to 1 %.
6. **Real clocks follow the record law where their error is set by phase noise**: caesium and GPS records
   grow almost linearly (exponent 0.86–1.00), as the record law says. The OCXO's count saturates (exponent
   ~0.1) under flicker noise. Steering only helps when the long-term part is better than the short-term part
   at the horizon: GPS + OCXO gains 1.75×; this caesium record is already limited by white phase noise of
   the 1 PPS measurement, so mixing in the quartz only adds its flicker.

## Faults and limits

* The tuned family is post hoc (amendment A1, before any time count). Its H2 is descriptive because precision
  was the optimisation target. Optimisation for d = 48, 64 was not finished; d = 64 rows cover the two
  registered families only.
* H3 counts at the fixed budget come from the exact asymptotic counter law (Markov-renewal large deviations,
  `counter_law`) with `N = F0 + sqrt(nR/2π)`, not from runs of 2,000/σ ticks; H6 checks that law to 1 % at
  800 ticks.
* The site reading is in the site basis; the Holevo count could be larger.
* Dephasing is charged zero entropy. A full account would charge it, and would lower the dephased shares
  further, so H4's conclusion stands.
* Entropy counted: `σ E[K]` plus the Shannon entropy of (K, site) (an upper bound on the system's entropy),
  which raises the ceiling and makes the test harder for the quantum clock.
* D1's forecast uses power-law fits with a low-frequency cutoff at the record length (flicker and
  random-walk FM have no stationary time-error increments); it is off by 41 % (D1) and 60 % (D2).
* D4 uses wall power (caesium 50 W, OCXO 2 W assumed). The OCXO's power is not in the record.

## Checks

* Classical ring: the semi-Markov computation agrees with the tilted-generator code of study TT (1.8298 vs
  1.8335 for a 4-state ring, different sampling grids) and with the exact ring formula `R = d tanh(σ/2d)`
  (2.96533 vs 2.96533).
* Tuned clock, H1: halving the time step changes N_T by 2 × 10⁻⁵ (34.9048 → 34.9055); 1,500 vs 6,000 sample
  times change it by 3 × 10⁻⁴; the exact counter law gives R = 36.049 vs 36.054 from the run.
* Full readout with the long-run step (0.04 vs 0.01): 21.537 vs 21.533 at 35 ticks.
* Probability mass of every computed law: 1 to within 2 × 10⁻⁹.
* Independent code (`nprime/better_clock_check.py`, `docs/results/BC1_independent_check.json`): the steady tick
  current from the null space of the full Lindblad generator agrees with the counter law to 2.5 × 10⁻⁹
  (J = 0.0410433); 3,000 Monte Carlo quantum-jump ticks give R = 41 ± 3.4 against 36.05 (1.5 standard errors).
* A second run of the data part (same downloaded records) reproduces every count exactly; tests pass.

## Prior work

Barato and Seifert (PRX 2016), Erker et al. (PRX 2017), Pearson et al. (PRX 2021), Pietzonka (PRL 2022), Woods
et al. (PRX Quantum 2022), Dost and Woods (2023), Meier et al. (Nature Physics 2025), Prech et al. (PRX 2025).
The coherent ring with one dissipative link and tuned couplings, and the observation that its precision beats
the classical entropy bound, are theirs.
