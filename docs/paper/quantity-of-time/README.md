# How much time is there? (study Q1, flagship paper)

Nihal Vellaramkallingal Sulaiman. LaTeX source: `main.tex` (long version with supplement) and `short.tex` (4-page letter, revtex4-2), pdflatex, inline bibliographies. Current version: draft v1.7 (v1.0 first draft; v1.1 after the two-pass review in `docs/reviews/2026-12-08-quantity-of-time.md`; v1.2 added the second law; v1.3 added the onset supplement; v1.4 combined all the sections below; v1.5 is the final combined draft in one narrative, with the quantum-square, quantum-records, relativity and predictions sections, checked twice in `docs/reviews/2026-12-08-quantity-of-time-v15.md`; v1.6 added the two currencies section and prior-work citations; v1.7 follows the hostile referee pass in `docs/reviews/2026-12-14-referee-flagship-dead.md`: the sharp every-length ceiling is withdrawn as refuted, and the uniqueness theorem and event ceiling are added).

Core study: `numbers.tex`, `table.tex` and `figs/fig1-4` come from

    nprime quantity --out q/                     # about 15 minutes on 4 cores
    nprime quantity-paper --results q/results.json --out docs/paper/quantity-of-time

Committed results: `docs/results/Q1_quantity_of_time.json`.

Sections added in v1.2 to v1.5, each with its own generator and committed results:

| Section | Files | Commands | Results |
|---|---|---|---|
| Measurement in real clocks and kinesin-1 | `experiment.tex`, `experiment_bib.tex`, `numbers_clocks.tex`, `table_kinesin.tex`, `figs/fig_clocks_data.pdf` | `pip install xlrd; nprime clocks --out clk/` (about 2 minutes; downloads ~40 MB of public data), then `nprime.clockdata.paper_inputs(results, 'docs/paper/quantity-of-time')` | `docs/results/Q1_real_clocks.json` |
| A second law for time | `secondlaw.tex`, `secondlaw_supp.tex`, `numbers_second_law.tex`, `figs/fig5_second_law.pdf`, `figs/fig6_price.pdf` | `nprime time-second-law --out q1b/ --paper docs/paper/quantity-of-time` (~15 s) | `docs/results/Q1b_second_law.json` |
| Quantum clocks | `quantum.tex`, `figs/fig5_quantum.pdf` | `nprime qclock --out qc/` (~10 s) | `docs/results/Q1c_quantum_clock.json` |
| Are the primes the optimal clock? | `optclock.tex`, `optclock_numbers.tex`, `optclock_table.tex`, `figs/fig5_optclock.*` | `nprime optclock --out oc/` (~7 min, 4 cores); `nprime optclock-paper --results oc/results.json --out docs/paper/quantity-of-time` | `docs/results/Q1_optimal_clock.json` |
| The prime clock (supplement: identity, unconditional bounds, rate) | `primeclock.tex`, `primeclock_numbers.tex`, `primeclock_table.tex`, `figs/fig5_clockrate.*` | `nprime primeclock --out pc/` (~15 min, 4 cores); `nprime primeclock-paper --results pc/results.json --out docs/paper/quantity-of-time` | `docs/results/Q1b_prime_clock_rate.json` (windows 1e18..1e30 reused from study T1c) |
| Entropy below the uncertainty border | `uncertainty.tex`, `numbers_uncertainty.tex`, `figs/fig6_uncertainty.pdf` | `nprime uncertainty --out qu/` (~10 s); `nprime uncertainty-paper --results qu/results.json --out docs/paper/quantity-of-time` | `docs/results/QU_quantum_uncertainty.json` |
| One-nat onset rule beyond the Gaussian case (supplement S4) | `onset_theorem.tex`, `numbers_onset.tex`, `figs/fig5_onset_theorem.*`; Lean identity `lean/NPrimeProofs/OnsetOneNat.lean` | `nprime onset-theorem --out q1o/` (~1 min); `nprime onset-theorem-paper --results q1o/results.json --out docs/paper/quantity-of-time` | `docs/results/Q1_onset_theorem.json` |
| The price of making an instant | `making.tex`, `price_numbers.tex`, `figs/fig7_making.pdf` | `nprime instant-price --paper docs/paper/quantity-of-time` (~2.5 min) | `docs/results/Q1c_instant_price.json` |
| Why the quantum clock squares e^(γ−1) | `qsquare.tex`, `qsquare_numbers.tex`, `figs/fig_qsquare.*` | `nprime qsquare` | see `nprime/qsquare.py` |
| Quantum records, decoherence and Loschmidt's paradox | `records.tex` | numbers from study T1c record time | `docs/results/T1c_record_time.json` |
| Is entropy relative, like time? | `relativity.tex` | numbers from study R1 relativity of entropy | `docs/results/R1_relativity.json` |
| Ten falsifiable predictions | `predictions.tex` | Lean `lean/NPrimeProofs/QuantityOfTime.lean`; prime forecast from `nprime primeclock` | (in the cited results files) |
| Independent checks for v1.5 | — | `python docs/reviews/quantity-checks/check_v15.py` | `docs/reviews/quantity-checks/check_v15.json` |

Suggested arXiv categories: cond-mat.stat-mech (primary), quant-ph, math.NT.

Integration: sections are merged by their own pull requests; the version number, `main.pdf`, `short.pdf` and the site PDFs are issued once per combined rebuild.
