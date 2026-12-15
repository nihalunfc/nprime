# Referee pass: "How much time is there?" (v1.6) and "The DEAD model" (v1.1)

14 December 2026. Two papers were sent through a simulated hostile peer review of the kind a
top statistical-mechanics or cosmology journal would apply. Each paper got two referee reports
written as adversarially as the evidence allows. Every point was then answered: fixed in the text,
answered by a check, or recorded as an open limitation. The revised versions are
**Quantity of Time v1.7** (`docs/paper/quantity-of-time/`, 49 pp, letter 4 pp) and **DEAD model
v1.2** (`docs/paper/dead-model/`, 14 pp). Independent checks are in
`docs/reviews/referee-2026-12-14/`.

Verdict key: **fixed** (text changed), **answered** (no change needed, reason given),
**open** (stated as a limitation; needs new work).

---

## Paper 1. How much time is there? Counting distinguishable instants (v1.6)

### Referee 1 (non-equilibrium statistical mechanics)

**Recommendation: major revision.** The central object, the mutual information between a uniform
time and the state, is reasonable and its asymptotics are handled competently. But the paper claims
more than it proves, one of its headline inequalities is false, and the choice of the measure is
asserted rather than justified.

1. **The sharp counting ceiling is false.** Section 4 conjectures `N_T ≤ F0 + sqrt(Σ/4π)` at every
   length, with `F0 = 1.14218`, for any current of a Markov jump process started in its steady
   state, and supports it with an "exact search found no violation". A four-state network in
   detailed balance (Σ = 0, rates 0.0016 to 148) holds `N_T = 1.1497` at T = 1 read with state and
   current, and `1.1468` at T = 2 read from the current alone. Both exceed `F0`. A conjecture
   refuted by a four-state example cannot stay in a flagship paper.
2. **Why `exp I` and not another functional?** The definition is presented as natural. Capacity,
   Fisher information, Rényi or min-entropy versions, or the expected posterior width would all
   "count instants". Without a characterisation the laws L0–L3 look like properties of an arbitrary
   choice, and the constants (1.142, `1/sqrt(4π)`) would change with it.
3. **Prior work on the measure.** `I(t; X_t)` as the number of distinguishable time points is in
   Monti and ten Wolde (2016, 2018), and clock time from accumulated Fisher distinguishability has
   been proposed (Sumaya-Martínez 2026). The paper must say exactly what is new.
4. **Proposition 1 is a growth law, not an inequality on `N_T`.** The paper itself finds an additive
   excess of 0.36–0.38. Any place where `N_T ≤ sqrt(Σ/4π)` is read as a bound on finite histories is
   wrong.
5. **The caesium comparison mixes categories.** The TUR does not apply to coherent, inertial clocks
   (Pietzonka 2022), and wall power is not the dissipation of the timekeeping degree of freedom.
   "1.6 times the ceiling" must carry both caveats where it is stated, including the abstract.
6. **One nat.** Why is emergence one nat and not 0.5 or 2? The threshold looks like a convention
   tuned to match.
7. **Several sentences overreach:** records "settle" Loschmidt's paradox (they need a blank, i.e.
   low-entropy, initial register — the past hypothesis by another name); "every result is computed
   exactly or checked by a second method" (proofs are not "computed"); the onset rule "tested in five
   systems" (three of those used the twin ratio, not the one-nat criterion).
8. **Is there any every-length bound?** If the entropy form fails, the paper should say what holds at
   finite T.

### Referee 2 (cosmology, quantum foundations, number theory)

**Recommendation: major revision.** The prime-clock material is careful and honestly labelled. The
cosmological and quantum interpretation is not.

1. **P10 is not a prediction.** "Planck times per Hubble time = `sqrt(S_dS/π)`" is an identity for any
   de Sitter horizon (`S_dS = π/(H L_P)²`). Listing it among ten falsifiable predictions inflates the
   count.
2. **The factor two "traced to the Born rule"** is an interpretation of `|ψ|² = ψψ*`, not a
   derivation. It must be labelled as such in the abstract and the letter.
3. **"Measured to 10^30"** refers to windows of 10^9 integers, not the whole history; this is stated in
   the body but should not be overread from the abstract. (Answered below.)
4. **Coherent clocks.** Coherence is known to loosen the classical TUR (Su et al. 2025); the quantum
   price section should cite this.
5. **The letter** repeats the Born-rule and cosmological statements without the qualifications of
   the long version.

### Response and fix log (v1.6 → v1.7)

| # | Point | Verdict | What changed |
|---|---|---|---|
| R1.1 | Sharp ceiling false | **fixed** | Counterexample re-verified independently (`referee-2026-12-14/check_ceiling_counterexample.py`: 1.149681 at T = 1 (state, K); 1.146847 at T = 2, K alone; detailed balance to 1e-14). Sec. 4 now states the sharp form is **false** for both readouts, gives the cause (intermittency; a Gaussian with the same variance profile gives 1.1398), what survives (asymptotic law; the Gaussian drift–diffusion class; no violation in 8,750 two-state two-channel networks) and that a universal `F*` is open, `F* ≥ 1.1996` (rates up to e^8; K alone 1.1815; the excess grows with the spread of time scales). Abstract, letter, limitations and ledger row C2′ updated. |
| R1.8 | Every-length bound | **fixed** | New Theorem 5 (event ceiling, study AX): `N_T ≤ N_Poi(Γ T)` at every length by data processing; every Markov jump process via uniformisation at `Γ_max`. Corollary: the accuracy–resolution trade-off `NR ≤ Γ` of Meier et al. (PRL 131, 220201, 2023) recovered. Activity form `N_Poi(A T)` stated as a conjecture (117 networks, share ≤ 0.983; the counterexample sits far below it). |
| R1.2 | Why `exp I` | **fixed** | New Proposition 1 (uniqueness, study AX): exact blocks + Faddeev grouping + multiplicativity + data processing + stage rule force `N = exp I(t; X_t)`; data processing alone leaves power means with `r ≤ 0`; scaling laws are `r`-independent, constants hold at `r = 0` only. Faddeev 1956, Hardy–Littlewood–Pólya, Aczél–Daróczy, Csiszár cited. |
| R1.3 | Prior work | **fixed** | Abstract now says the quantity was used before for biochemical clocks; "What is new" adds Sumaya-Martínez 2026 and Su et al. 2025, and lists the axioms and the event ceiling as the new items. |
| R1.4 | Growth law vs bound | **answered** | Already stated in v1.1+ (Sec. 3, Limitations); abstract keeps `≲` and now adds "asymptotically". |
| R1.5 | Caesium | **fixed** | Abstract: "for its wall power (the relation does not cover coherent clocks)". Body already explained via Pietzonka 2022 and P6. |
| R1.6 | One nat | **fixed** | Sec. 7: any fixed threshold gives the same exponent; the value only sets the constant; one nat is the unit at which the optimal test's error falls by `e` (Stein). |
| R1.7 | Overreach | **fixed** | "settle" → "give a reading of … given that the records began blank"; "every numerical result"; "consistent with five further systems", with a sentence that three used the twin ratio. |
| R2.1 | P10 | **fixed** | Relabelled "identity, not a test"; abstract says nine predictions; the cosmological remark now calls it an identity. |
| R2.2 | Born rule | **fixed** | "I interpret the factor two as…" (abstract); letter: "a factor two that I read as the Born rule". |
| R2.3 | 10^30 | **answered** | The body says "exact windows of 10^9 integers"; whole-history exact to 10^12 and 4×10^18 (time-tests). |
| R2.4 | Coherence | **fixed** | Su et al. 2025 cited. |
| R2.5 | Letter | **fixed** | Letter v1.7 carries the event ceiling, the refutation and the qualified Born/cosmology statements. |

Still **open** (stated in the paper): a universal `F*`; the activity ceiling; optimality of the
phase reading beyond small `d`; the quantum exponent `a*`; Hardy–Littlewood for the prime limit.

---

## Paper 2. The DEAD model (v1.1)

### Referee 3 (complex systems and control)

**Recommendation: major revision.** The question is interesting and the pre-registration is
commendable. The headline comparison is built into the assumptions, and several statements are
broader than the toy models allow.

1. **"Same entropy budget" is not what is compared.** Measurement information is equalised (`b`
   nats per site), but communication is free for both architectures. The comparison is of equal
   measurement information.
2. **The 72/72 result is driven by the latency assumption** (one tree hop per world tick). That must
   be stated where the headline is stated, not only in the figure caption.
3. **Curie–Weiss is not decentralised.** Every spin reads the total magnetisation, which violates
   condition D of the paper's own definition. It can be a reference, not a DEAD example.
4. **Closure is approximated by linear R².** Bertschinger closure is a conditional mutual
   information; a linear-prediction gain is a proxy, without error bars. Near criticality critical
   slowing down alone makes the magnetisation predictable from itself.
5. **The summary of Model D contradicts its results.** "Above the transition the macro's future is
   set by the macro" — but the ordered phase was excluded; the evidence is from just below `β_c`.
6. **Rosas' Ψ.** Rosas et al. present Ψ > 0 as sufficient, not necessary. A negative Ψ is not "a
   negative result for them".
7. **The relaxation price does not "predict"** which architecture holds more instants; it is an upper
   bound.
8. **Abstract miscount.** "Eight predictions were registered" — the scorecard lists fifteen.

### Referee 4 (cosmology)

**Recommendation: minor-to-major revision.** Model C is a neat restatement but the cosmological
reading needs care.

1. **Backreaction is contested.** Green and Wald (PRD 83, 084020, 2011) argue that small-scale
   inhomogeneities cannot mimic dark energy when the metric stays near a background. The paper
   should cite this and limit its claim to the ensembles computed.
2. **"Gaussian curvature never makes the average accelerate"** rests on four values of `σ_κ`.
3. **"Gravitational collapse is where a decentralised universe loses its past"** is a statement about
   one readout (present density) of dust patches.
4. **Curvature numbers.** The DESI DR2 + CMB value `Ω_k = 0.0023 ± 0.0011` should be cited to the
   DESI collaboration; Chen and Zaldarriaga discuss how the sign depends on the data combination.
5. **Event horizons** exist for a positive cosmological constant that stays constant; with evolving
   dark energy this is conditional.
6. **Model B.** "Loses the past at light speed" and "half a light-crossing time": the data show
   near-chance recovery (0.50–0.52) by t ≈ 20 on a 24-cell ring, i.e. within one crossing time, and
   the information is moved to the bath, not destroyed. The light-cone result is shown for two
   linear rules only. The closed-ring entropy dip is a partial recurrence, not a Poincaré recurrence.
7. **Table: "time count bounded by the recurrence time"** is not derived; the proven bound is the
   number of states (law L0).

### Response and fix log (v1.1 → v1.2)

| # | Point | Verdict | What changed |
|---|---|---|---|
| R3.1 | Budget | **fixed** | Question, abstract and Model A text say "same measurement information"; communication explicitly uncharged; added to limits. |
| R3.2 | Latency | **fixed** | "with one tree hop per world tick" in abstract and results. |
| R3.3 | Curie–Weiss | **fixed** | Model D states CW violates D and is an exactly solvable reference only; limits updated. |
| R3.4 | Linear proxy | **fixed** | Closure is stated as a linear-R² proxy, no error bars; critical slowing down named as an alternative reading. |
| R3.5 | Contradiction | **fixed** | "Close to the transition, on the disordered side … the ordered side was excluded." Abstract: "nearly closed … as the transition is approached from the disordered side". |
| R3.6 | Ψ | **fixed** | "sufficient but not necessary"; result "agrees with their framework … limits their use as onset detectors". |
| R3.7 | Relaxation price | **fixed** | "consistent with … which bounds the count but does not fix this ordering" (two places). |
| R3.8 | Count | **fixed** | "Fifteen predictions were registered … (the fourth model was added later and not registered)". |
| R4.1 | Backreaction | **fixed** | Green–Wald 2011 cited; claim limited to these ensembles. |
| R4.2 | "Never" | **fixed** | "In the four ensembles tested". |
| R4.3 | Collapse | **fixed** | "In this model, read through present density alone … other readouts were not tested." |
| R4.4 | Ω_k | **fixed** | DESI DR2 (arXiv:2503.14738) cited for 0.0023 ± 0.0011; Chen–Zaldarriaga for data dependence; full titles. |
| R4.5 | Horizons | **fixed** | "If the dark energy stays a positive cosmological constant…" |
| R4.6 | Model B wording | **fixed** | Checked against `DM_dead_model.json` (f = 1: 0.522 at t = 20, plateau 0.519; f = 4: 0.499). Text: near chance within one crossing time; information moves to the bath; light-cone result for two linear rules; partial recurrence. |
| R4.7 | Table | **fixed** | "at most the number of states (law L0)". |

Bertschinger et al. reference completed (2006 chapter; 2008 BioSystems follow-up). Still **open**:
robust (median) mixing; nonlinear reversible rules; shear and pressure in Model C; an information-
theoretic (not linear) closure estimate with error bars.

---

## The refuted ceiling elsewhere in the programme

The every-length form `N_T ≤ F0 + sqrt(Σ/4π)` is also stated as a surviving conjecture in the
following papers. Each must carry the correction in its next version (wording as in Sec. 4 of
the flagship v1.7):

- **Which entropy pays for time?** (`docs/paper/time-currencies/`, abstract and "Counting").
- **Thirteen pre-registered tests** (`docs/paper/time-tests/`, abstract, TT1 and verdicts table): TT1
  "works" on its registered grid, but the conjecture it tested is false.
- **Physics laws in time-count form** (`docs/paper/physics-laws/`): the zeroth-law certificate
  `Σ ≥ 4π(N_T − F0)²` relies on the sharp ceiling and is not valid at short times.
- **Time-theme review** (`docs/paper/time-review/`): the pending slot for the ceiling proof should
  record the refutation.

Corrected in this pass: ledger row C2′ and the falsifier table in `docs/research/TIME_THEORY.md`,
and the "two ceilings" paragraph in `docs/research/TIME_AXIOMS.md`.
