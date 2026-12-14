# Study OL: is the origin of life a one-nat onset? — results

Pre-registration: [LIFE_ONSET_PREREG.md](LIFE_ONSET_PREREG.md) (rules 3:28 PM ET, amendment E 3:36 PM ET, 14 Dec 2026). Code `nprime/life_onset.py`, figures `nprime/paper_life_onset.py`, every number `docs/results/OL_life_onset.json`. Run time about 2 minutes (pre-registered run) plus 2.5 minutes (amendment) on 4 cores.

## Verdict of the pre-registered rules: partly supported

| Test | Rule | Result | Label |
|---|---|---|---|
| A1 | f_RAF in [1, 2] for n = 8, 9, 10 (code check) | 2.54, 2.52, 2.61: **fail** as written | Known check |
| A2 | n = 8: RAF networks C ≥ 1 nat, others < 1 nat (majorities) | 0 of 33 RAF networks reach 1 nat: **fail** | Pre-registered |
| A3 | f_C(n) within ×1.5 of f_RAF(n) | no crossing at any n: **fail** | Pre-registered |
| A4 | emergent fraction at n = 8 ≥ at n = 6 | 0 = 0: pass only as a tie at zero (uninformative) | Pre-registered |
| A5 | RAF networks count more instants (majority of cells) | 15 of 16 cells: **pass**, but every cell median N_T within 2 % of 1 | Pre-registered |
| B1 | replicators: C < 0.01 past the threshold, ≥ 1 nat inside | max past 4e-11; max inside 6.0 / 5.8 / 5.6 nats (σ = 2/10/100): **pass** | Pre-registered |
| B2 | twin onset L* ∝ ε^−1 (exponent 0.8–1.2) over ε 0.02–0.3 | 0.39, 0.63, 0.74: **fail** | Pre-registered |
| B3 | N_T smaller when the copy keeps the master | 1.003 vs 4.04, 1.0005 vs 2.93, 1.0001 vs 1.99: **pass** | Pre-registered |

A2, A3 fail and B1 passes, so by the rule fixed in advance the claim "chemistry becomes biology at one nat" is **partly supported**.

## What the failures mean

- **A1** failed on a counting convention, not the code. Counted as Hordijk and Steel count (one reversible reaction per split, same catalysts both ways), the same code gives f_RAF = 1.25, 1.28, 1.30 for n = 8, 9, 10 (E1, pass), matching their f ≈ 1.2 at n = 10. Per directed reaction the threshold is about twice that, as it must be.
- **A2, A3** failed because the pre-registered chemistry (outflow δ = 0.2) never ignites at n = 7, 8: the networks hold RAFs of hundreds of reactions but fewer than one molecule is present on average. A RAF on paper is not a living chemistry: its catalysts have to be present at the same time as its reactants, and fast outflow prevents that.

## Exploratory runs (amendment E, written before they were run)

- **E2, δ = 0.05.** The same networks now ignite. A2 passes (64 % of RAF networks reach 1 nat; 92 % of non-RAF networks stay below). The one-nat crossing comes at f_C = 1.38, 1.55, 2.33 for n = 6, 7, 8, against f_RAF = 2.08, 2.42, 2.54: within ×1.5 only at n = 8 (n = 6, 7 just outside, ratios 1.51 and 1.56). The largest median C grows with size (4.9, 21, 92 nats at n = 6, 7, 8): an extensive grade, as for a first-order switch.
- **E2, δ = 0.02.** Every chemistry is alive from the start, even with no RAF (spontaneous reactions keep up with slow outflow); C stays below 1 nat almost everywhere (A2 fails again). There is no switch, so nothing emerges.
- **E3.** In the asymptotic range ε = 0.003–0.03 the twin onset exponent is 0.77, 0.91, 0.99 for σ = 2, 10, 100: the first-order clause of the onset theorem holds for strong selection (σ = 10, 100 inside 0.8–1.2) and not for weak selection.
- **E4.** At the threshold, weak selection (σ = 2) has C growing like L (0.22 → 64 nats from L = 16 to 2048): dead and living sequences coexist. For σ = 10 and 100 the grade is bounded (peak about 6 nats).

## Post-hoc check (Exploratory, after amendment E): where the nat lives

Of the 76 networks with C ≥ 1 nat at δ = 0.05, 66 ignite inside the recorded window (a jump from about 5 to hundreds of molecules within ~50 steps). Split at the ignition: after it, median C = 0.13 nat (15 of 55 still ≥ 1); before it, median C = 1.08 nats (26 of 49 ≥ 1). The living state on its own is not emergent by this test: once alive, the molecules are present nearly independently. The nat lives in **the switch** and in the **flickers that precede it** (short catalytic bursts in the dead chemistry). One nat is reached before ignition, not after it. **Unexpected.**

## Time count

Living chemistries and kept sequences tell almost no instants apart (cell medians of N_T between 1.00 and 1.43, single networks up to 1.83). Replicators past the error threshold count 2–4 instants in 200 generations because their sequence melts in a readable way. A system that keeps itself the same is, by its own macro, a poor clock: the instants belong to the transition, not to the state.

## DEAD model link (Exploratory)

At n = 8 (33 RAF networks), the decentralised RAF survives the removal of a random molecule 98.8 % of the time, its centralised twin (all RAF catalysis moved to one hub) 90.5 %. At δ = 0.05 the decentralised chemistry has median C = 52 nats, the hub version 2.9 nats: concentrating control in one molecule makes the chemistry less robust and much less collective.

## Prior work

Kauffman (1971, 1986, 1993); Hordijk & Steel (2004, and later RAF papers; f ≈ 1–2); Mossel & Steel (2005); Vasas, Fernando, Santos, Kauffman, Szathmáry (2012) on RAF dynamics and evolvability; Eigen (1971), Eigen & Schuster (1979); Jain & Krishna (1998); Adami (2015) information-theoretic origin of life; England (2013); Marshall et al. (2021) assembly theory and its critiques. The one-nat test, the twin onset rule and the time count are from this project.

## Rerun and checks (2026-12-14, 3:50 PM ET)

- **Full rerun from scratch** (`nprime life-onset`, then `--amend`, then `--split`, fresh output folder): every number of the autocatalytic chemistry (all seeds, C, N_T, RAF sizes, knockouts) reproduced exactly. The exact quasispecies numbers agree to about 1e-9 nats (the sparse eigensolver starts from a random vector); three of 24 values of L* in amendment E3 moved by one site at the one-nat boundary, and the E3 exponents are unchanged at two decimals (0.91, 0.99).
- **Independent solver.** The quasispecies law from 20,000 steps of power iteration matches the eigenvector to 2e-16; C at L = 256 agrees to 1e-13 (ε = 0.05 and 0.3). Mutation-matrix columns sum to 1 within 6e-13.
- **RAF property.** For 30 random networks at n = 8, f = 3, every reaction of the maximal RAF found has its reactants in the RAF closure of the food set and at least one catalyst there (0 violations).
- **Unit tests** `tests/test_life_onset.py` (network counts, RAF with a food catalyst and with none, Poisson-binomial = binomial, quasispecies past and inside the threshold).
