# Study G2: the hierarchy theorem of emergence

Extends study G1 ([EMERGENCE_THEORY.md](EMERGENCE_THEORY.md)); written up as sections 7-11 of the
emergence-theory paper, draft v1.1 (`docs/paper/emergence-theory/hierarchy.tex`).

Run: `nprime emergence-hierarchy --cache DIR --out g2/` (about 8 minutes on one core; downloads three
open NWB files of DANDI:000017, about 0.8 GB, needs `h5py`), then
`nprime emergence-hierarchy-paper --results g2/results.json`. `--quick` runs in seconds without data.
Results: `docs/results/G2_emergence_hierarchy.json`.

## Results

1. **Hierarchy theorem (proven).** Groups with any internal law that interact through their summed
   macro variables (the maximum-entropy coupling) are exactly a Curie-Weiss model of soft spins whose
   single-spin law is the group's macro law. As the number of groups grows, the next level orders at
   `G_c = n inf_h h^2 / (2 Lambda(h)) <= n / Var(M_b)`, with equality iff the group macro is strictly
   sub-Gaussian. Every ferromagnetic Ising group (GHS) satisfies it, short-range lattices included.
   Leptokurtic groups (antiferromagnets, dilute spin-1 groups) order early and abruptly.
2. **Oscillator exception (derived, exact in Ott-Antonsen).** Clusters lock globally at
   `1 = (K2/4) [ (1+r^2)/D2 + (1-r^2)/(K1 r^2 + D2) ]`. The phase-only term is Skardal and
   Restrepo's Eq. 30 (2012); the amplitude term is new. OA growth rates match the dispersion relation
   to about 1e-5.
3. **How many levels (proven + exact).** Per-node budgets `b_v` sum to the total correlation exactly
   and bound each node; a full hierarchy needs branching `k >= 1 + 1/tau`, so depth at most
   `ln N / ln(1 + 1/tau)`; nodes of two ordered binary children never reach one nat. Checked on exact
   nested (Dyson-type) hierarchical magnets up to N = 4096.
4. **Mouse brain (measured).** Neurons -> areas -> brain, three Steinmetz et al. (2019) sessions,
   spontaneous activity. The theorem's one-mode reduction of the fitted precision matrix predicts the
   pattern of inter-area correlations (r 0.74-1.00) and about half their size; the brain level sits
   at renormalised coupling 0.18-0.44, far below emergence, as the measured brain-level collective
   information (0.02-0.06 nats) confirms.

Prior work and what is new: see the paper, Sec. 2, "Added in v1.1".
