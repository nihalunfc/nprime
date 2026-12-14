# Study PR: a second law for partial readouts (pre-registration)

Author: Nihal Vellaramkallingal Sulaiman. Registered 2026-12-14 before any PR code was run.
Ledger row S-B (`docs/research/TIME_THEORY.md`): a stretch of fixed length loses instants as it
moves later, for the full Markov state. Study TS found the law fails for hidden-Markov readouts
(58 of 600 random cases rose, largest rise 0.0044). This study replaces the failure with an exact law.

## Claim (proof in PARTIAL_READOUT.md)

Let `X` be a time-homogeneous Markov chain, `Y = readout of X` (deterministic or noisy, fixed
in time), `τ` uniform on `{0..W}`, and write, for the window starting at `s`,

    c_Y(s) = I(τ; Y_{s+τ}),  c_X(s) = I(τ; X_{s+τ}),  H(s) = c_X(s) − c_Y(s) = I(τ; X_{s+τ} | Y_{s+τ}),
    L(s) = c_X(s) − c_X(s+1) = I(τ; X_{s+τ} | X_{s+τ+1}) ≥ 0      (S-B, already proven).

Then, exactly,

    c_Y(s) − c_Y(s+1) = L(s) + H(s+1) − H(s).

So the visible count can rise only by drawing down the **hidden time information** `H`
(what the hidden part knows about the moment that the readout does not). Corollaries:
(i) `c_Y + H = c_X` obeys the second law; (ii) `c_Y(s') ≤ c_Y(s) + H(s)` for every `s' > s`;
(iii) a rise of the visible count is a witness of hidden memory of at least that many nats;
(iv) if `Y` is itself Markov (lumpable), no rise is possible.

## Hypotheses

* **PR-H1** identity holds to `1e-10` in 1,200 random hidden-Markov readouts (600 with the S5
  generator and seed, 600 new with seed 20261214, including deterministic lumpings).
* **PR-H2** every observed rise is at most `H(s) − H(s+1)` (implied by H1), and at most `H(s)`.
* **PR-H3** 0 rises in 300 random exactly lumpable chains.
* **PR-H4** (corollary ii) over all cases, `max_{s'>s} [c_Y(s') − c_Y(s)] ≤ H(s)`; report the
  largest share used.
* **PR-H5** (exploratory) adversarial hill-climbing (d = 3–5 hidden states, binary readout)
  for the largest single-step rise. Registered expectation: rises stay below 0.1 nats, i.e.
  small compared with `ln 2`. This could fail and will be reported either way.
