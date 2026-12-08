# GB1 scripts

Run from a scratch directory with `nprime` installed (`pip install -e .`).
They write .npy tables (hundreds of MB) and JSON into the current directory;
nothing goes into the repository. See ../GOLDBACH.md for the order and results.
`analyse2.py` is the sieve-depth sweep of the random model (needs ~8 GB per run).

v1.2 (8 Dec 2026, the factor of two):
- `parity_run.py 1e8,1e10,1e12,1e14` – exact partial counts G_y in windows of 2^23 values of 2n, one global
  normalisation (no trend removal), against the parity-corrected HL prediction (~4 min, 4 cores).
- `sieve_check.py 1e8 20 13,1000 1e6` – Monte Carlo draws of the z-sieved local model through the same
  estimator, against `predicted_fano_sieved` (checks the derivation).
- `block_bias.py 1e12 23 1e4,1e5,1e6,1e7` – how much of the variance the per-block trend removal of v1.0–v1.1
  takes out when y is longer than a block.
