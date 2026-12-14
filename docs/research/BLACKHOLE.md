# Study BH1: counting the instants in black-hole evaporation (results)

Nihal Vellaramkallingal Sulaiman, 14 December 2026. Pre-registration: `BLACKHOLE_PREREG.md` (committed
before any run). Code `nprime blackhole --out DIR` (`nprime/blackhole.py`, about 11 min on 4 cores);
paper `docs/paper/blackhole-instants` (Draft v1.0); numbers `docs/results/BH1_blackhole.json`.

Time count `N_T = exp χ`, χ = Holevo information between a uniform moment and the observer's state.

| | Hypothesis | Verdict | Numbers |
|---|---|---|---|
| H1 | Hawking register = half-blank record, `N_T/(n+1) → 1/4` | works | closed form = matrix to 1e-15; 0.296 at n=12, 0.2514 at n=400 |
| H2 | Unitarity buys instants | works | 45/45 runs; n=12: 5.86 vs 3.85 (×1.52) |
| H3 | Extra instants only after the Page time | partial | first half: mean 0.045 nats but single runs to 0.099 (bound 0.05, missed); second half +0.68 nats (≥0.57 every run) |
| H4 | Slot-by-slot observer sees only the Hawking count | works | max difference 0.027 nats |
| H5 | Whole hole + radiation ≥ 0.95(n+1) | fails | mean 0.97, minimum 0.789 (last scrambles act on 1–2 qubits) |
| H6 | Radiation learns *when* something fell in only after the Page time | works | < 0.1 nats before; 1.00–1.02 nats one emission after; 1.385 of ln 4 = 1.386 at the end; Hawking 0 |
| H7 | Hayden–Preskill reproduced (code check) | works | early diaries after Page time; diary at step 6 within 3 emissions; step-8 window empty (vacuous) |
| H8 | SYK scrambler suffices, one-nat threshold τ* in [0.1, 3] | works | τ* = 2.73 (n=8), 2.46 (n=10); Page curve within 0.061 nats of Haar at τ ≥ 5 |

Post hoc (not registered):
- If post-Page states were perfectly distinguishable, `N_T^U/(n+1) → 1/2`; data lie below (0.451 at n=12), so the
  unitary limit is between 1/4 and 1/2, open.
- An unscrambled (coal-like) emitter counts more instants than a scrambling hole (SYK τ = 0.05: 6.0 vs 4.3 at n=8).
- Timing information crosses one nat exactly one emission after the Page time in every seed.

Physical scale (model, speculative): solar-mass hole, S_BH = 1.0e77 nats, ~3.9e76 quanta; counter 7.9e37 instants,
ordered Hawking record 9.7e75; ~5e39 ℓ_P² of horizon per counted instant, far above the R1 floor of 116 ℓ_P².

Limits: ≤ 12 radiation qubits, ≤ 20 Majoranas; no greybody, spin, continuum or backreaction. Vacuum convention for
empty register slots is a choice. Moving-mirror models were not run (registered as prior work only).
Next: larger n via random circuits / tensor networks to fix the unitary prefactor; moving-mirror continuum count;
timing information for K > 4 and for infall after the Page time (expected delay ≈ scrambling + log2 K qubits).

## Double-check (14 Dec 2026)

- Full rerun from scratch reproduced `BH1_blackhole.json` exactly (every number identical; seeds fixed).
- Independent routes (`docs/research/blackhole_check/`): Hawking count by brute-force enumeration of p(t, x) equals the
  closed form at n = 4, 8, 12; unitary counts rebuilt with full-space unitaries and einsum partial traces match to 1e-15
  (n = 6, 9); the Haar Page curve at n = 12 matches Page's 1993 average-entropy formula to 0.009 nats; the final timing
  count via the Gram matrix of the four pure final states equals the density-matrix value (1.38584); SYK ground-state
  energy per Majorana −0.048 at N = 16–20, the expected finite-N value (−0.041 at large N).
