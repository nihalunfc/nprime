# Study PR: a second law for partial readouts

Author: Nihal Vellaramkallingal Sulaiman. Registration: `PARTIAL_READOUT_PREREG.md` (commit 040ef60,
pushed before any code ran). Code `nprime/partial_readout.py`; results `docs/results/PR_partial_readout.json`
(`python -m nprime.partial_readout --out DIR`, about 3 minutes on one core).

## The problem

Ledger row S-B says a stretch of fixed length holds fewer and fewer distinguishable instants
as it moves later. The proof needs the full Markov state. When only part of the state is read
(a hidden-Markov readout), the count of a stretch can rise: study TS found rises in 58 of 600
random cases. Real measurements are always partial, so the law needs a form that survives.

## Result: two exact laws for what is actually read

Notation: `τ` uniform on `{0..W}`; window starting at `s`; `c_Y(s) = I(τ; Y_{s+τ})` is the log
count of the readout, `c_X(s)` the same for the full state.

**Law 1 (hidden ledger).** Let `H(s) = I(τ; X_{s+τ} | Y_{s+τ})`, the *hidden time information*:
what the unread part knows about the moment that the readout does not. Then

    c_Y(s) − c_Y(s+1) = L(s) + H(s+1) − H(s),     L(s) = I(τ; X_{s+τ} | X_{s+τ+1}) ≥ 0.

The identity is bookkeeping (`c_X = c_Y + H`); the content is that `L ≥ 0` (row S-B) and
`H ≥ 0`. Consequences: `c_Y + H` never rises; a rise of the read count is paid for by draining
`H`; and the read count can never exceed an earlier value by more than the hidden time
information held at that earlier time, `c_Y(s') ≤ c_Y(s) + H(s)` for all `s' > s`.

**Law 2 (visible witness).** Without knowing anything hidden,

    c_Y(s+1) − c_Y(s) ≤ V(s) = I(τ; Y_{s+τ+1} | Y_{s+τ}).

Proof: `I(τ; Y') ≤ I(τ; Y, Y') = I(τ; Y) + I(τ; Y' | Y)`. `V(s)` is how much the next reading
tells about the moment beyond the current reading. It is computed from two-time statistics of
the readout alone, and it vanishes when the readout's own transition law does not change across
the window (in particular for a Markov readout). So **a rising count is a witness that the
readout is not a closed Markov description**, and its size is a lower bound on the hidden
memory involved. Law 2 was added after the registration and is labelled post hoc.

## Registered tests

| | Hypothesis | Result | Verdict |
|---|---|---|---|
| PR-H1 | identity to 1e−10 in 1,200 hidden readouts | max residual 6e−17 (600 replayed TS cases + 600 new, half of them deterministic lumpings). The identity holds by construction, so this checks the code, not physics | pass (trivial) |
| PR-H2 | every rise ≤ `H(s) − H(s+1)` and ≤ `H(s)` | 0 violations; 58 of 600 replayed TS cases and 38 of 600 new cases rise, the largest by 0.0036 and 0.0042 nats | pass |
| PR-H3 | 0 rises for lumpable readouts | 0 rises in 300 exactly lumpable chains | pass |
| PR-H4 | `max_{s'>s} c_Y(s') − c_Y(s) ≤ H(s)` | 0 violations; at most 17 % of `H` used | pass (loose) |
| PR-H5 | adversarial single-step rise stays below 0.1 nats | hill-climbing on 3–5 hidden states with a binary readout reached 0.137 (4 states) and **0.199 nats** (5 states) | **fail** |
| post hoc | Law 2, rise ≤ `V(s)` | 0 violations in all 1,500 cases and 9 climbs; largest share of `V` used 0.47 | holds (theorem) |

PR-H5 is a failed guess about size, not a failed law: rises of a fifth of a nat in one step are
possible when several hidden states share one reading, and Laws 1–2 still bound every one of
them. The replayed TS cases reproduce the TS count of 58 rising cases exactly (TS reported the
largest rise as 0.0044 in `N_T` units; here 0.0036 in nats).

## What changes in the ledger

Row S-B keeps its scope (full state). New rows: S-B′ (Law 1, proven) and S-B″ (Law 2,
proven). The TS "failure" becomes a measurable effect: for any recorded signal, a rise of the
windowed time count beyond `V` is impossible, and a rise at all signals hidden memory.

## Open

The adversarial maximum grows with the number of hidden states (0.004, 0.14, 0.20 nats for 3, 4,
5); whether a single step can rise by more than `ln 2` with a binary readout is open. Law 2 on
real data needs `V` estimated from finite samples (bias-corrected), the natural next test.
