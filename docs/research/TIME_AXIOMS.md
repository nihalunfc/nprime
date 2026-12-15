# Study AX: why the time count is exp I, and the clock accuracy–resolution law as a corollary

Author: Nihal Vellaramkallingal Sulaiman. Code `nprime/time_axioms.py`
(`python -m nprime.time_axioms --out DIR`, about 8 minutes on 4 cores), results
`docs/results/AX_time_axioms.json`, tests `tests/test_time_axioms.py`.

## Part 1. Which counts of instants are possible?

A history has `T` equally weighted instants and a readout `X_t`. A count of instants should
be `T` divided by how many instants a typical reading leaves confused. The question is which
"confusion" and which "typical" are allowed.

**Setting.** For a reading `x`, the posterior `p(t | x)` leaves `c(x)` instants confused. The count
is `N = T / M(c; p(x))`, where `M` is a weighted mean of the confusions over readings
(a Kolmogorov–Nagumo quasi-arithmetic mean). For a history with unequal weights `π`, replace
`T` by `exp H(π)`.

**Axioms.**

| | Axiom | Meaning |
|---|---|---|
| B | Exact blocks | A readout that reports which of `T/k` equal blocks the instant is in gives `N = T/k` |
| G | Grouping | The confusion of one reading obeys Faddeev's grouping rule; it is symmetric and continuous |
| M | Independent clocks multiply | Two independent histories read together give `N₁N₂` |
| D | Data processing | Coarse-graining or adding noise to the readout never raises `N` |
| S | Stage rule | Reading `Y` then `Z`: `ln N(Y,Z) = ln N(Y) + E_y ln N(Z | y)` |

**Theorem AX1.** B and G force `c(x) = exp H(t | X = x)` (Faddeev 1956). M forces the mean to
be a power mean `M_r`. An idle second clock of length `k` multiplies every confusion by `k`,
so `M` is homogeneous, and homogeneous quasi-arithmetic means are power means (Hardy,
Littlewood and Pólya, *Inequalities*, Thm 84). This gives the family `N_r = T / M_r(e^{H(t|x)})`.

* D holds exactly when `r ≤ 0`.
  * *Proof for r ≤ 0.* Any garbling is a split that adds independent noise, followed by merges.
    A split leaves every posterior, and so `N_r`, unchanged. Merging two readings with weights
    `λ` and `1 − λ` gives confusion `c_m ≥ c_x^λ c_y^{1−λ}`, by concavity of `H`. For `r = 0`,
    that is the claim. For `r < 0`, `c_m^r ≤ (c_x^r)^λ (c_y^r)^{1−λ} ≤ λc_x^r + (1−λ)c_y^r`
    by AM–GM, which is the claim after the sign flip of `1/r`.
  * *Counterexample for every r > 0.* Take `T = n + 1`. Reading `x` pins `t = 0`. Reading `y`
    appears with probability `1/n` at each other instant. All other readings pin their instant.
    Merging `x` and `y` raises `N_r` once `2^{r+1} n^{r/2} < 1 + n^r`. At `n = 4096` the counts are:

    | r | before merge | after merge |
    |---|---|---|
    | 0.5 | 3974 | 4056 |
    | 1 | 2049 | 3858 |
    | 2 | 64 | 1366 |

    For `r ≤ 0`, merging lowers the count.
* S holds only for `r = 0`. Take `T = 2b` with two halves. `Y` names the half; `Z` resolves the
  first half fully and says nothing in the second. Then S demands `N = 2√b`. `N_r` gives
  `T / ((1 + b^r)/2)^{1/r}`, which equals `2√b` only at `r = 0`, by the strict power-mean
  inequality. At `b = 16`: S gives 8, while `r = −1` gives 17 and `r = 1` gives 3.76.
  Over 2,000 random two-stage readouts, `r = 0` deviates by at most 1e−15 nats and every other
  `r` by up to 0.03–0.21 nats.

**Hence, within the family of power-pooled counts, B, G, M, D, S leave one count, `N_T = exp I(t; X_t)`.** The setting already assumes that a count is `T` divided by a quasi-arithmetic mean of posterior confusions, and S is the chain rule, the classical property that selects Shannon information among Rényi-type measures. Counts outside the family (capacity, Fisher information, minimum-error counts) are not excluded. Without S, the
family `r ∈ [−∞, 0]` survives (`r = −∞`: `T / min_x c(x)`, the count of the best reading). The stage rule
is what selects the mutual information, as grouping selects Shannon's entropy among Rényi's.

**Prior work and what is new.** Characterisations of Shannon entropy and mutual information
(Faddeev 1956, Rényi 1961, Aczél–Daróczy 1975, Csiszár 2008) are classical. The quantity
itself was used for biochemical clocks by Monti and ten Wolde (2016, 2018). New here: the
axioms stated for a count of instants, the data-processing cut `r ≤ 0` for power-pooled
counts, and the robustness check below.

**What depends on the choice (U4).** Exact counts for `r` from −2 to 2:

| Law | Depends on r? | Values |
|---|---|---|
| Record law | No | `N_T/(N+1) → e^{−h(p)/p}`: 0.2501–0.2505 at `N = 3200` for every `r` |
| Square-root exponent of counters | No | |
| Counter constant `sqrt(J²/4πD)` | Yes, only at `r = 0` | `r = 0` gives 0.408 at `T = 1600` (theory 0.399 plus the 0.36 excess); `r = −1` gives 0.48; `r = 1` gives 0.37 |
| Zero-drive constant 1.142 | Yes, only at `r = 0` | `r = 0` gives 1.141; other `r` give 1.127–1.163 |

So the scaling laws are robust to how instants are counted. The constants single out `exp I`.

## Part 2. The accuracy–resolution law of clocks as a corollary

Meier, Schwarzhans, Erker and Huber (PRL 131, 220201, 2023) showed that a clock whose
elementary events are memoryless, at total rate `Γ`, has accuracy `N` (ticks until it is off by
one tick) and resolution `R` (ticks per unit time) with `N R ≤ Γ`.

**Theorem AX2 (event ceiling, every length).** Suppose a clockwork is driven by a Poisson
stream of identical events at total rate `Γ`, and its state depends on `t` only through the
event count `n_t`, plus noise independent of `t`. Then `t → n_t → X_t` is a Markov chain, and
by data processing, for every `T`:

> `N_T(X) ≤ N_Poi(ΓT)`, where `N_Poi(λ)` is the count of a Poisson counter read at a uniform time in `[0, λ]`.

`N_Poi(λ) = sqrt(λ/2π) + c_∞ + o(1)`, computed exactly to `λ = 10⁴`:

| λ | 1 | 10 | 100 | 1000 | 10⁴ |
|---|---|---|---|---|---|
| `N_Poi(λ)` | 1.0947 | 1.7456 | 4.3928 | 12.9915 | 40.2602 |

The excess `c_∞ ≈ 0.361` is extrapolated, close to the counter excess of the quantity-of-time paper.
Several event types are covered too: the total count is sufficient for `t`.

**Agreement with Meier et al. at leading order.** A renewal tick counter with accuracy `N` and resolution
`R` has `N_T = sqrt(N R T / 2π)(1 + o(1))`, from the counter law with `J = R` and
`2D = R/N`. The ceiling then gives `N R ≤ Γ`. This passes through the asymptotic counter law and is a consistency check, not a new proof of their theorem. Ladder clocks (`d` events per tick, `N = d`,
`R = Γ/d`) reach it: the implied `2π(N_T − c)²/(ΓT)` is 0.9986–0.9932 for `d = 1`–8 at
`ΓT = 6400`, approaching 1 from below. All 24 ladder cases lie under the ceiling.

**Corollary (uniformisation).** Every finite Markov jump process is such a clockwork once it is
uniformised at its largest escape rate `Γ_max`. So for any readout, at every `T`,
`N_T ≤ N_Poi(Γ_max T)`. Checked on 117 random 2–4-state networks with readout (state, current):
0 violations, largest share 0.92.

**Conjecture AX3 (activity form, a sharp kinetic uncertainty ceiling).**
`N_T ≤ N_Poi(A T)`, with `A` the steady activity (mean jumps per unit time). Checked on the
same 117 networks: 0 violations, largest share 0.983. This is the every-length form of the
KUR ceiling `sqrt(A T / 2π)` in the paper.

**Two ceilings.** Instants are limited both by entropy, asymptotically `sqrt(Σ/4π)` (row C2; the
every-length form `F0 + sqrt(Σ/4π)`, row C2′, was refuted on 14 Dec 2026 by an equilibrium network
with `N_T = 1.1497` at Σ = 0, so the comparison below uses it only as a reference curve), and by
events, `N_Poi(A T)`. On a uniform ring with affinity `F` per step, the entropy ceiling binds for
`F < F_c` and the event ceiling for `F > F_c`, where `F tanh(F/2) = 2` gives `F_c = 2.399` nats.
In the random networks the event ceiling was the tighter one in 16% of cases.
