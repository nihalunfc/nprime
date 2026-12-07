# Emergence onset rule against real data

N Prime side study, 7 December 2026. Nihal Vellaramkallingal Sulaiman, Independent Researcher.
Follows [EMERGENCE.md](EMERGENCE.md) (the rule and hypothesis H-E1 tested here).
Code: `nprime emergence-real --cache DIR --out DIR` (`nprime/emergence_real.py`, figures in
`nprime/emergence_real_figs.py`). It downloads the public data into `--cache` (about 1.2 GB, never
committed) and takes about 8 minutes on 4 cores. Numbers: [`docs/results/emergence_real/results.json`](../results/emergence_real/results.json).

## What was tested

The simulation study gave a rule in three parts:

1. **Continuous emergence** (order grows smoothly past a threshold): the group size needed is
   N\* ≈ C · ε^−(2β+γ), where ε is the distance to the threshold, and the starting state is forgotten.
2. **Discontinuous emergence** (order jumps): a critical seed share ρ\* sets the onset, and ρ\* does not
   depend on N.
3. **H-E1 (speculative):** how the members' differences are laid out (their discrepancy) sets the
   onset size, not only their spread.

The question here is whether real systems follow it. Four kinds of data were used.

| System | Data | What varies in the data |
|---|---|---|
| Fireflies (*Photinus carolinus*) | Sarfati, Joshi, Martin, Hayes, Iyer-Biswas, Peleg, *eLife* 12:e78908 (2023); [github.com/owingit/emergent_periodicity](https://github.com/owingit/emergent_periodicity) | real group size, N = 1, 5, 10, 15, 20 in one tent |
| Neurons (mouse retrosplenial cortex) | DANDI:000987 (Peyrache lab; Skromne Carrasco et al., *Curr. Biol.* 2024), 14 sessions, 30 to 70 units | the same neurons awake and in slow-wave sleep |
| Social adoption | Centola, Becker, Brackbill, Baronchelli, *Science* 360:1116 (2018) | committed-minority share, 15% to 35%, in groups of 20 to 30 |
| Power grids | Rydin Gorjão et al., *Nat. Commun.* 11:6362 (2020) | grid size, about four orders of magnitude |

## Results

### 1. Fireflies: a real onset near 15, steeper than any fixed-distance law

![Left: inter-burst intervals for 1 to 20 fireflies with the middle half marked. Right: spread of the beat against N on log-log axes, with the data falling much faster than the mean-field and fastest-firefly baselines](../figures/emergence_real/r01_fireflies.jpg)

Order parameter: how sharp the collective beat is, measured by the spread of the time between flash
bursts (interquartile range divided by the median; smaller = more periodic).

| N | intervals | median (s) | spread IQR/median | fastest-firefly baseline |
|---|---|---|---|---|
| 1 | 136 | 67.9 | 2.30 | 2.36 |
| 5 | 87 | 12.5 | 0.94 | 0.96 |
| 10 | 109 | 12.6 | 0.87 | 0.88 |
| 15 | 116 | 11.8 | **0.39** | 0.79 |
| 20 | 344 | 13.0 | **0.18** | 0.72 |

* The spread falls as **N^−1.15** between N = 5 and 20 (bootstrap 95% CI −1.55 to −0.85). The
  mean-field finite-size law (N^−1/2) is outside the interval.
* Up to N = 10 the data match the "fastest firefly sets the beat" baseline (the earliest of N
  independent single-firefly intervals) to within 2%. From 10 to 20 fireflies the spread falls
  **4.8×**, against 1.2× for the baseline. The beat becomes periodic between N = 10 and 15
  (spread below 0.5 first at N = 15), as Sarfati et al. report.
* The original authors fitted a coupling strength that rises with N (0.16 at N = 5 and 10, 0.20 at
  15, 0.30 at 20). In a tent of fixed size, adding fireflies also brings them closer together, so
  **N and the distance to the threshold ε move together**. A law N\*(ε) at fixed ε cannot be read off
  directly. With ε = ε(N), the onset is the first N where N ≥ C · ε(N)^−ν̄, and a rising ε(N)
  makes the switch steeper than any power of N. This is consistent with the sharp step seen
  between 10 and 15.

**Verdict:** the onset exists and sits at N ≈ 10 to 15. The rule holds once ε is allowed to depend
on N. As a law at fixed ε it cannot be tested with these data, because the experiment does not
separate the two knobs.

### 2. Neurons: the twin test meets a floor

![Left: population synchrony against number of neurons sampled, sleep above wake, both levelling off. Right: ratio of sleep to wake synchrony against N, levelling off below 4 in every session](../figures/emergence_real/r02_neurons.jpg)

The same neurons were compared in two states: slow-wave sleep (the "ordered twin") and awake
exploration (the "disordered twin"). The order parameter is the Golomb synchrony χ(N) of N randomly
chosen neurons (50 ms bins; 20 ms and 100 ms in `results.json` agree). ρ is the mean pairwise
correlation (mean covariance divided by mean variance). For random subsamples,
χ²(N) = ρ + (1 − ρ)/N.

| | awake | slow-wave sleep |
|---|---|---|
| ρ, median over 14 sessions | 0.020 | 0.090 |
| ρ, range | 0.005 to 0.066 | 0.042 to 0.133 |

* Sleep is about **3.9×** more correlated than wake (median over sessions).
* **4× twin test:** never reached. The ratio χ_sleep/χ_wake cannot exceed √(ρ_sleep/ρ_wake), which is
  between **1.15 and 3.74** across sessions.
* **2× twin test:** reachable in 6 of 14 sessions, at **N\* = 37 to 230 neurons** (median 73). Only one
  session recorded enough neurons to see it directly (N\* = 48 of 50 recorded).
* **Where the rule breaks.** The simulations assume that the disordered twin's order goes to zero in
  a large crowd (order ∝ N^−1/2 below the threshold). Awake cortex keeps a residual correlation
  ρ_wake > 0. Then the twin test with factor f has a finite answer only if ρ_ordered > f² ρ_disordered:

  N\*_f ≈ (f² − 1) / (ρ_ordered − f² · ρ_disordered),

  and N\* is infinite otherwise. Near a threshold the ordered side's ρ shrinks like ε^2β. So any
  floor on the disordered side cuts the power law off at a finite ε, and below that ε no group size
  is large enough. *Derived here; the algebra is elementary.*
* Number of neurons recorded is not the size of the interacting network, so this data cannot measure
  ν̄ itself. That needs networks of controlled size (cultures or organoids of different sizes).
* Kind of emergence: the bimodality of the population count is higher in sleep than awake in 13 of
  14 sessions (0.34 to 0.53 against 0.25 to 0.43). It stays below the 0.555 cut-off for
  bimodality in all of them. From 30 to 70 neurons, the data cannot classify slow-wave synchrony as
  switch-like (discontinuous).

**Verdict:** synchrony emerges in sleep in the mean-field form. The size rule needs a floor
correction, and with real residual correlations the stricter (4×) onset never happens.

### 3. Social adoption: the critical share does not depend on N, but its value is not universal

Centola et al. (2018), 194 people in 10 online groups of 20 to 30, a naming convention, and a
committed minority:

* the largest committed share that failed was **21%** and the smallest that succeeded was **25%**;
  below 25%, on average 6% of the others switched; at 25 to 27%, 72% to 100% switched;
* their model, fitted to the players (memory 12), gives the same tipping share for
  N = 20 to 100,000.

The second part of the rule (a critical share, independent of N) holds. The value does not carry over:
the Watts cascade runs in the simulation study gave **0.7% to 3.2%** (threshold 0.18, 8 to 14 links).
That is about 10× lower than the 25% measured in people. The critical share is set by the adoption
rule (memory, thresholds, who meets whom). The rule says that it does not depend on N, but it does
not say what number it is.

**Verdict:** holds qualitatively. The number must be measured per system.

### 4. Power grids: the finite-size term, and a floor again

Rydin Gorjão et al. (2020) measured frequency recordings from 12 synchronous areas (17 locations),
from the Faroe Islands to Continental Europe. Frequency noise falls roughly as **N^−1/2** (N = people
served) over about four orders of magnitude, then **levels off** for the largest grids. That is the
finite-size term of the rule in the synchronised (above-threshold) state. The levelling off is the
same kind of floor found in the neurons. The raw series (OSF project m43tg, Zenodo 3744121) are
1.9 GB and could not be reached from the build machine, so this point rests on the published
analysis. `emergence_real.grid_stats()` reads the CSVs for a local re-run.

**Verdict:** consistent with the rule. Not re-measured here.

### 5. H-E1 (layout of differences)

None of these datasets varies how the members' differences are laid out at fixed spread, so H-E1 is
**untested by real data**. Systems where the layout can be set by hand are the right next step:
coupled electrochemical oscillators, metronome arrays, and LED/firefly playback experiments.

## Scorecard

| Part of the rule | Fireflies | Neurons | Adoption | Grids |
|---|---|---|---|---|
| A size onset exists | **yes**, N ≈ 10 to 15 | 2× only, N\* 37 to 230; 4× never | n/a (push type) | n/a (always synchronised) |
| Finite-size law N^−1/2 | **no**: N^−1.15, because ε rises with N | mean-field form holds (subsampling) | n/a | **yes**, published |
| N\* ≈ C ε^−(2β+γ) at fixed ε | not separable | broken by the floor ρ_disordered > 0 | n/a | n/a |
| Critical share independent of N | n/a | n/a | **yes** (21 to 25%) | n/a |
| Value of the critical share universal | n/a | n/a | **no** (25% vs 0.7 to 3.2%) | n/a |
| H-E1 | untested | untested | untested | untested |

## Flags

* **Floor correction (derived here).** In real systems the disordered side is never perfectly
  disordered. With a residual order ρ_d, the onset size is N\*_f ≈ (f² − 1)/(ρ_o − f²ρ_d) and is
  infinite when ρ_o < f²ρ_d. The pure power law N\* ∝ ε^−(2β+γ) holds only while ρ_d ≪ ρ_o/f². It was
  seen in neurons and is suggested by the levelling off in grids. The algebra is simple; the point
  is that it decides whether an onset exists at all.
* **Fireflies sharpen faster than any fixed-distance law.** The spread falls 4.8× from 10 to 20
  fireflies, against 1.2× for the fastest-firefly baseline. The likely reason is that density raises
  the coupling as N grows. This is a measured result; the explanation is a hypothesis.
* Not a new law. Parts 1 and 2 of the rule hold qualitatively. The exact exponent of part 1 has
  not yet been measured on a real system where N and ε can be set separately.

## Next

* A real ν̄: a dataset where size and distance to the threshold vary separately, such as neuron
  cultures of controlled size or firefly playback at fixed density.
* Power grids: re-run `grid_stats` on the OSF/Zenodo series on a machine that can reach them.
* H-E1: an oscillator experiment where the frequency layout (random, golden-ratio, evenly spaced)
  is set by hand.

## References

* Sarfati, Joshi, Martin, Hayes, Iyer-Biswas, Peleg, "Emergent periodicity in the collective synchronous
  flashing of fireflies", *eLife* 12:e78908 (2023).
* Skromne Carrasco et al., *Current Biology* (2024), doi:10.1016/j.cub.2024.05.048; data DANDI:000987.
* Golomb, "Neuronal synchrony measures", *Scholarpedia* 2(1):1347 (2007).
* Centola, Becker, Brackbill, Baronchelli, "Experimental evidence for tipping points in social
  convention", *Science* 360:1116 (2018).
* Rydin Gorjão et al., "Open database analysis of scaling and spatio-temporal properties of power grid
  frequencies", *Nat. Commun.* 11:6362 (2020).
* Watts, *PNAS* 99:5766 (2002).
