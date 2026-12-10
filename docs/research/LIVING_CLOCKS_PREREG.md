# Study LC1: the quantity of time held by living clocks — pre-registration

Written and committed **before any phase was extracted or any time count computed** (2026-12-10, 2:45 AM ET). Read so far: file layouts, column meanings, record lengths, light-sensor columns, and a Lomb–Scargle period check on the first 40 SCN tracks of each file (to find the frame unit, see D1). Results go in [LIVING_CLOCKS.md](LIVING_CLOCKS.md); nothing here is edited after the run except dated amendments.

## Question

The paper *How much time is there?* defines the quantity of time of a clock as N_T = exp I(t; X_t), t uniform over a history of length T: the number of instants its reading X_t tells apart. Its companion note *Ten ways to break the quantity of time* (prediction P3) says that a circadian clock read from its **phase alone forgets days**: N_T stays at the number of instants one cycle can tell apart, while the same clock **with a cycle counter** keeps gaining instants (~ sqrt(T · t_c) for a free-running clock with coherence time t_c). This study tests that, and three related claims, on living clocks at four levels: single neurons, a coupled tissue, whole animals, and people; and it reports what a molecular motor gives for comparison.

## Data (fixed now; all public, none committed to the repository)

- **SCN neurons.** per2py demo recording (J. H. Abel et al., github.com/johnabel/per2py, GPL-3.0; lab of the dual-colour Per2iLuc paper, Shan et al., *Neuron* 2020): one mouse suprachiasmatic-nucleus slice (`012218NMS`), TrackMate tracks of single-cell bioluminescence in two colours (green = Cre-recombined cells, red = the other cells), three consecutive segments of 668 / 672 / 797 frames: **Pre** (untreated), **TTX** (1 µM tetrodotoxin, blocks the action potentials that couple the cells), **Wash** (TTX removed). 118 / 107 / 149 tracks.
- **Fruit flies.** VANESSA-DAM example data (A. Ghosh et al., github.com/orijitghosh/VANESSA-DAM, MIT): Trikinetics DAM locomotor counts, 1 min bins. (i) `Control_1_DD`, `Long_1_DD`, `Long_2_DD`: 3 × 32 flies, 8 days in constant darkness (free-running). (ii) `SP1minCtM027`: 32 flies, 29.5 days; the light column shows LD 12:12 for 8 days, 8:16 for 13 days, 4:20 for 3 days, then **5.5 days of darkness**. (`Early10days15minbin` has no light information and is not used.)
- **People.** pyActigraphy test recordings (G. Hammad et al., github.com/ghammad/pyActigraphy, GPL-3.0): `example_01`…`example_05.AWD`, wrist actigraphy, 1 min epochs, 12.8–21.7 days, living under the natural light–dark cycle (entrained).
- **Molecular motor (comparison, no new analysis).** Kinesin-1 MINFLUX results already in the repository (`docs/results/Q1_real_clocks.json`, Wolff et al., *Science* 2023, 13 conditions).

**D1 (frame unit).** per2py's code labels SCN frames as 0.25 h, which would give ~47 h periods (the first 40 tracks of the Wash file peak at 184–194 frames). The frame interval cannot be pinned from the repository, so **every SCN quantity is measured in cycles of the clock itself**. N_T is unit-free, so no conclusion depends on the frame length.

## Estimators (fixed now)

**Signal.** SCN: track intensity per frame (tracks with ≥ 90 % of the segment's frames; gaps linearly interpolated). Flies and people: activity counts summed into 30 min bins (people: AWD epochs; flies: rows with status 1). Each signal is detrended by subtracting a centred moving average one nominal period wide (SCN 190 frames, others 24 h), then z-scored.

**Rhythmic individuals.** Lomb–Scargle periodogram on the detrended signal over periods 0.6–1.6 × nominal; an individual is rhythmic if the peak's false-alarm probability (Scargle 1982, M = N/2 independent frequencies) is < 0.01. Only rhythmic individuals enter H1–H4; counts of non-rhythmic ones are reported. Flies dead before the end (no counts in the last 24 h) are dropped.

**Phase.** Zero-phase 4th-order Butterworth band-pass (periods 0.6–1.6 × the individual's peak period P0), Hilbert transform, unwrapped phase φ(t) in cycles; the first and last 0.5 P0 are dropped.

**Time error and coherence.** Calibrated reader: x(t) = φ(t) − (a + b t), the residual of a straight-line fit (the reader knows the individual's own rate). Time in cycles τ = b t. Structure function S(τ) = ⟨(x(t+τ) − x(t))²⟩ (cycles²). Fit S = s₀ + 2Dτ on 0.25 ≤ τ ≤ T/2. Coherence time t_c = 1/(4π²D) cycles. Growth exponent α: slope of ln S vs ln τ on 1 ≤ τ ≤ T/2 (only where T ≥ 3 cycles).

**Model time count.** With V(τ) = s₀ + 2Dτ (floored at s₀ > 0): counter reading X | τ ~ N(τ, V(τ)), phase-only reading X | τ ~ wrapped N(τ mod 1, V(τ)), τ uniform on [0, T]. N_T = exp I(τ; X) computed numerically (2,000 time points, X grid 0.002 cycles). Reported at T = 1, 2, 3 … cycles up to the record.

**Model-free population count.** For populations recorded against one common clock (each fly file, the SCN slice, the five people on calendar time): the record is cut into instants of 0.25 cycle (nominal period); each individual's φ at the centre of each instant is one sample. Phase-only reading: φ mod 1 in 8 bins; counter reading: φ − φ_ref in bins of 1/8 cycle, φ_ref = population median phase at the first instant. I = plug-in mutual information between instant and bin, minus the mean over 50 permutations of the instant labels. N_T,pop = exp I, computed on the first T cycles for T = 1, 2, …

**Collective clock (SCN).** Slice signal = mean of the z-scored detrended tracks; same t_c estimator. Kuramoto order parameter R(t) = |⟨e^{2πiφ_j(t)}⟩_j| over rhythmic cells.

## Hypotheses (pass/fail fixed now)

- **H1 (phase forgets days, counter does not).** In each group of free-running records (SCN Pre, SCN Wash, flies DD 8 d) and in the entrained people, for ≥ 80 % of rhythmic individuals: N_T,phase(T_end) ≤ 1.3 × N_T,phase(1 cycle) **and** N_T,counter(T_end) / N_T,phase(T_end) ≥ 0.5 × T_end (T_end = whole cycles in the record: SCN 3, flies 7, people 12). Model-free: for every fly file and for the people, N_T,pop phase-only at T_end ≤ 1.3 × its value at 1 cycle, and N_T,pop counter ≥ 2 × N_T,pop phase-only at T_end.
- **H2 (coupling buys time).** SCN single cells: median t_c(Pre) / median t_c(TTX) ≥ 1.5 with Mann–Whitney one-sided p < 0.01, and the same for Wash vs TTX.
- **H3 (the tissue is a better clock than its cells).** Slice-signal t_c ≥ 2 × median single-cell t_c in Pre and in Wash; and median R over time: Pre > TTX and Wash > TTX.
- **H4 (entrainment changes the law).** Entrained clocks keep a bounded time error: median α < 0.5 for people and for the SP flies in LD 8:16; free-running clocks diffuse: median α ≥ 0.7 for flies DD 8 d. Within the SP flies: α(DD 5.5 d) > α(LD 8:16) in ≥ 70 % of flies rhythmic in both.

**Reported, no pass/fail.** The thermodynamic floor implied by each clock's precision: a cycle counter with diffusion D (cycles² per cycle) needs at least Σ_cycle ≥ 1/D k_B of entropy production per cycle (thermodynamic uncertainty relation); its time count ceiling is sqrt(Σ/4π k_B). For kinesin the measured efficiency η = 4π N_T²/Σ from Q1. SCN cell-type (green vs red) differences. Recovery time course of R in Wash.

## Verdicts

Each hypothesis is reported pass / fail. "Phase forgets days" is **supported** if H1 passes in every group, **partly** if it passes in some, else **not supported**. Faults, data that could not be reached, and every place an estimator was stuck are listed in the results file.

## Amendment A1 (2026-12-10, 3:05 AM ET; written after the first full run, which is stated item by item)

0. **Time stamp.** The header says 2:45 AM ET; the pre-registration was committed at 2:33 AM ET (commit d208c17, 07:33 UTC), which is the record.
1. **Calibration bias (changed before any real record was analysed).** A synthetic check of the pipeline (phase-diffusing oscillators, 8 cycles) showed that fitting S = s₀ + 2Dτ to the residual of a straight-line calibration underestimates D by a factor ~6 (the calibration removes most of the wander at lags near T/2). D is therefore fitted as S = s₀ + D · g(τ), with g the exact expected structure function of a unit diffusion after the same calibration (closed form, `calibrated_brownian_S`). The naive value is kept in the results as `D_naive`. The floor on s₀ is max(fitted s₀, ½ S(0.25 cycle), 1e-5).
2. **Bugs fixed after the first run.** (a) AWD files carry marker lines such as `71 M`; the reader takes the first number. (b) The people's binned activity was kept as a 2-D array, so the first run reported 0 of 5 people rhythmic; fixed. The SCN and fly outputs of that first run had been seen when the fix was made; no estimator setting was changed for them.
3. **H1 record length.** "T_end = whole cycles in the record" is applied per individual (its own floor(T)). The example numbers in the text (flies 7, people 12, SCN 3) are also run exactly as written and reported; with 7 for flies, 81 of 86 flies are skipped because the 0.5-cycle edge cut leaves them just under 7 cycles.
4. **Exploratory, added after seeing the results** (labelled as such in the write-up): a data-quality check of the SCN slice (common-mode share, jumps, rhythm amplitude); the growth exponent α that pure diffusion plus white noise would give with each individual's fitted s₀, D and record length; the estimator validation table at 3, 8 and 20 cycles.
