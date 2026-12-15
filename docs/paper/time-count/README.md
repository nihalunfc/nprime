# How many instants can a system tell apart?

Short core paper (draft v0.1, 15 Dec 2026). It restricts the long draft *How much time is there?*
(`docs/paper/quantity-of-time`, v1.7) to the results that are proved or certified, and states the
dependence of the count on the weight given to the reference time.

- Build: `pdflatex main.tex` (twice).
- `check_weights.py` writes `weights.json` and `weights_numbers.tex` (ratio of the Jeffreys-weight count to the
  uniform-weight count for a Gaussian counter; limit `sqrt(4/e)`).
- Other numbers come from the sources named in "Data and code": counters and records from
  `docs/results/Q1_quantity_of_time.json`, the event ceiling from `docs/results/AX_time_axioms.json`, the
  counterexample from `docs/research/CEILING_PROOF.md` and `docs/results/CP_counterexample_net.json`.

Not carried over from v1.7, and not relied on: quantum clocks, the prime clock, the onset rule,
measured clocks, cosmological remarks, the arrow of time, and the price of the second instant (withdrawn).
