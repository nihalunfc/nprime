# Clay problems: Yang–Mills existence and mass gap (lattice study)

N Prime side study, 7 December 2026. Nihal Sulaiman, Principal Investigator.
Code: [`nprime/clay_ym.py`](../../nprime/clay_ym.py), `run(out, quick=False)`. Full run about 750 s on **one** core
(numba, no parallelism); `quick=True` about 25 s. Every run is seeded and deterministic.
Numbers: `clay_ym.json` in the output folder. Figures `y01.png … y09.png`. Test: `tests/test_clay_ym.py`.

**This study does not solve, and does not claim progress on, the Clay problem.** It measures, on small
lattices and with error bars, the quantities the problem is about, so that a reader can see what the
problem says, what numerical physics already knows, and why that knowledge is not a proof.

Labels: **Proven** (published theorem), **Exact** (computed with no error, e.g. a series in closed form),
**Empirical** (our Monte Carlo measurement, with statistical error), **Reproduction** (our measurement of
a published number), **Open** (nobody knows), **New observation** (something we saw that we did not expect;
none of ours is new physics).

## 1. The problem, made precise

Jaffe and Witten (2000) ask: for every compact simple gauge group G (e.g. SU(2), SU(3)), prove that a
quantum Yang–Mills theory exists on four-dimensional space-time R⁴ satisfying axioms at least as strong as
Wightman's or Osterwalder–Schrader's, and prove that it has a **mass gap** Δ > 0: every state other than
the vacuum has energy at least Δ. Two separate things are asked: *existence* (a mathematically complete
construction of the continuum theory) and the *gap*.

What is known:

| Statement | Status |
|---|---|
| Lattice gauge theory (Wilson 1974) is a well-defined statistical-mechanics model for any lattice spacing a and any coupling | Proven (finite-dimensional integrals) |
| At strong coupling (small β) every lattice gauge theory confines and has a mass gap (Osterwalder–Seiler 1978) | Proven, but only for coarse lattices, far from the continuum |
| Compact U(1) in 3D has a mass gap for every β (Polyakov 1977; Göpfert–Mack 1982) | Proven |
| Compact U(1) in 4D has a massless (Coulomb) phase at large β (Guth 1980; Fröhlich–Spencer 1982) | Proven |
| Ultraviolet stability of 4D lattice Yang–Mills under renormalisation-group blocking (Bałaban 1980s) | Proven (partial programme, no gap) |
| Constructions of continuum Yang–Mills in 2D, and partial results in 3D | Proven (2D); partial (3D) |
| Continuum 4D Yang–Mills exists with a gap Δ > 0 | **Open** (the Clay problem) |
| Lattice simulations give m₀₊₊/√σ ≈ 3.4–3.7 in 4D SU(2)/SU(3), ≈ 4.7 in 3D SU(2) | Empirical (many groups, decades) |

The gap is a property of **non-abelian** (or otherwise confining) dynamics, not of every gauge theory:
4D electromagnetism (U(1)) has a massless photon. Any proof must use what is special about SU(N).

## 2. Method

* Wilson action S = β Σ_p (1 − ½ Re Tr U_p) for SU(2) (β = 4/(ag²) in 3D, β = 4/g² in 4D), and
  S = β Σ_p (1 − cos θ_p) for compact U(1). Periodic L^d lattices, time = last direction.
* Updates: SU(2) heat bath (Kennedy–Pendleton 1985 for βk > 2, an exact Creutz-type draw below), plus 3
  over-relaxation sweeps per heat-bath sweep (3D); U(1) heat bath from the von Mises distribution plus 2
  over-relaxation sweeps. SU(2) elements are unit quaternions; links stay unitary to 10⁻¹⁵ (tested).
* Static potential: Wilson loops W(R,T) built from APE-smeared spatial links (Albanese et al. 1987; 6 steps,
  ε = 0.5) and bare temporal links; V(R) = ln[W(R,T)/W(R,T+1)] at T = 4; fit V₀ + σR − π(d−2)/(24R)
  (Lüscher term fixed) on R ≥ 2.
* String tension cross-check: torelon (spatial Polyakov loop) mass m_P(L) = σL − π/(3L) (d = 3).
* 0++ glueball: zero-momentum sums of R×R spatial Wilson loops (R = 2…5) at 4 smearing levels (3, 6, 10, 16
  APE steps), connected correlator matrix, generalized eigenvalue problem at t₀ = 0, t = 1 (whitened,
  near-degenerate directions dropped), effective mass m_eff(t) = ln[C(t)/C(t+1)] (cosh form). Plateau rule:
  the first t ≥ 1 where m_eff(t) and m_eff(t+1) agree within 1.5σ.
* Errors: jackknife over 40 bins of consecutive measurements (20 for the smaller runs). Ratios: independent
  errors combined in quadrature (slightly conservative, correlations ignored).

## 3. Results

### 3.1 Code checks against hand calculations (y01) — Exact vs Empirical

![y01](../figures/clay_ym/y01.png)

At small β the plaquette must follow the strong-coupling result I₂(β)/I₁(β) ≈ β/4 (Exact single-plaquette
term); at large β the weak-coupling result 1 − (N²−1)/(dβ), i.e. 1 − 1/β (3D) and 1 − 3/(4β) (4D) (Exact leading
order). Our 8³ value at β = 0.5 is 0.1231 ± 0.0006 against I₂/I₁ = 0.12372; at β = 14, 0.9274 ± 0.0001 against 1 − 1/14 = 0.929
(next order not included). In 4D the curve crosses over smoothly near β ≈ 2.2 (no phase transition: Creutz 1980).
On 8⁴ we reproduce the known plaquette values at β = 2.3, 2.4, 2.5: 0.60208(33), 0.63054(26), 0.65241(18) (literature ≈ 0.6024, 0.6301, 0.6517;
Reproduction, small volume).

### 3.2 Confinement in SU(2), 2+1 dimensions (y02) — Reproduction

![y02](../figures/clay_ym/y02.png)

| β | L | ⟨½TrU_□⟩ | σa² from V(R) (fit χ²/dof) | σa² from torelon | a√σ (V(R)) |
|---|---|---|---|---|---|
| 5.0 | 12 | 0.786843(38) | 0.0962 ± 0.0007 (0.5) | 0.1044 ± 0.0028 | 0.3102 ± 0.0011 |
| 6.0 | 16 | 0.824756(20) | 0.0624 ± 0.0003 (7.3) | 0.0658 ± 0.0010 | 0.2497 ± 0.0007 |
| 7.5 | 20 | 0.861530(16) | 0.03694 ± 0.00015 (61) | 0.0395 ± 0.0006 | 0.1922 ± 0.0004 |

(10 000, 10 000 and 6 000 measurements; each separated by 1 heat-bath + 3 over-relaxation sweeps.)
**Flag:** the V(R) fit with a fixed Lüscher term is poor at β = 6 and 7.5 (χ²/dof = 7 and 61): our statistical
errors on V(R) are far smaller than the systematic error of the fit form at R√σ ≲ 1.3, so the quoted
statistical errors on σ from V(R) understate the true uncertainty.

The rescaled potentials (V − V₀)/√σ against R√σ fall on one curve: the string picture with the universal
Lüscher term. The box sizes are L√σ = 3.7, 4.0 and 3.8, so finite-volume effects should be small (Teper 1998 uses
L√σ ≳ 3). **Unexpected (flagged):** σ from the torelon is 3–8 % *higher* than σ from V(R), a 2–10σ difference
at our precision. Most likely cause: V(R) is fitted at short distances (R√σ ≲ 1.3), where higher-order
string corrections beyond the Lüscher term bias σ downward; the torelon at t = 1 may in turn carry some
excited-state contamination. We quote both.

### 3.3 The mass gap: lightest glueball (y03, y04) — Reproduction

![y03](../figures/clay_ym/y03.png)

| β | am₀₊₊ (plateau t) | m/√σ, σ from V(R) | m/√σ, σ from torelon | Teper 1998 continuum |
|---|---|---|---|---|
| 5.0 | 1.441 ± 0.054 (t=1) | 4.64 ± 0.18 | 4.46 ± 0.18 | 4.718 ± 0.043 |
| 6.0 | 1.205 ± 0.029 (t=1) | 4.82 ± 0.12 | 4.70 ± 0.12 | |
| 7.5 | 0.922 ± 0.016 (t=1) | 4.80 ± 0.09 | 4.64 ± 0.09 | |

The effective mass is flat from t = 0 to t = 1 (and t = 2 within errors) at all three β, after the variational
analysis; the plateau starts very early, so residual excited-state contamination at t = 1 cannot be excluded
beyond the quoted errors.

Teper (1998) gives the continuum value m₀₊₊/√σ = 4.718 ± 0.043 for SU(2) in 2+1 dimensions. Our values at
each β agree with it within about 1σ (statistical); the straight-line extrapolation in σa² gives
4.89 ± 0.18 (χ² = 0.40 for 1 degree of freedom). Using the torelon σ instead gives values 4.46–4.70 (weighted mean of the V(R)-based ratios: 4.79 ± 0.06). Either way: the
lightest state of pure SU(2) glue has a mass about 4.7 times √σ, and this ratio does not drift towards 0 as
the lattice gets finer.

![y04](../figures/clay_ym/y04.png)

√σ/g²: our lattice values (0.388, 0.375, 0.360 from V(R); 0.404, 0.385, 0.373 from torelons) are within a few percent of Teper's fitted curve, but a straight line
in 1/β through our three coarse lattices extrapolates to 0.305 ± 0.003 (statistical error only), about 9 % below
Teper's continuum 0.3353 ± 0.0018. **Flag:** this is a systematic error of the extrapolation (β ≤ 7.5 is too
coarse to fix the curvature in 1/β; Teper used finer lattices), not a contradiction. A proper continuum
limit needs β ≳ 10 and L ≳ 32, beyond this one-core budget.

### 3.4 Gap vs no gap: compact U(1) in 4D (y05, y06, y07) — Reproduction

![y05](../figures/clay_ym/y05.png)

On 8⁴ the plaquette jumps from 0.595 to 0.652 (Creutz ratio χ(2,2) from 0.33 to 0.17) between β = 1.005 and 1.010, next to the infinite-volume first-order
transition β_c = 1.0111 (Arnold et al. 2003). With 200 sweeps per β the hot- and cold-start branches agree
within errors (largest difference 0.004 in the plaquette, at β = 1.010): the metastability on 8⁴ is short-lived, so **we do not resolve a
hysteresis loop** (a 4⁴ quick run does show one; it is too small to mean much).

![y06](../figures/clay_ym/y06.png)

The decisive test is the lightest energy at the smallest momentum p = 2π/L as the box grows. In the Coulomb
phase (β = 1.5) we measure E = 1.347(13), 0.958(20), 0.753(13), 0.620(9) for L = 4, 6, 8, 10, matching the free massless photon 2 asinh(sin(π/L)) =
1.317, 0.962, 0.748, 0.609: the energy goes to 0 as L → ∞ (**no gap**). In the confined phase (β = 0.8) the
same operator gives E = 3.59(18), 3.59(16), 3.45(11), 3.82(13) (from t = 0→1 only: the signal is gone by t = 2), flat in L and close to the leading strong-coupling glueball mass
−4 ln[I₁(0.8)/I₀(0.8)] ≈ 3.97 (**gap**).

![y07](../figures/clay_ym/y07.png)

The Creutz ratio χ(2,2) (a short-distance proxy for σa²) halves abruptly across the U(1) transition (0.33 → 0.17; it
does not reach 0 on a 2×2 loop because the Coulomb 1/R force still contributes at such short distances), while for SU(2)
in 4D it decreases smoothly with β (it shrinks because a shrinks, not because confinement is lost).

### 3.5 SU(2) in 3+1 dimensions on a tiny box (y08) — Empirical, small volume

![y08](../figures/clay_ym/y08.png)

On 8⁴ (500 measurements each, smeared V(R) at T = 2): a√σ = 0.364 ± 0.003 (β = 2.3), 0.236 ± 0.005 (2.4), 0.140 ± 0.006 (2.5). Literature (Fingberg, Heller & Karsch 1993; Bali, Schilling & Schlichter 1995; approximate) gives
a√σ ≈ 0.37, 0.26, 0.19. β = 2.3 agrees; at β = 2.4 and 2.5 the 8⁴ box is only L√σ ≈ 2 and 1.5 wide, the
flux tube is squeezed and our σ comes out **low** (by 10 % and 25 %): a finite-volume effect, flagged, not a
physics result. We did not attempt a 4D glueball (needs ≥ 16⁴ and ~10⁵ sweeps).

### 3.6 Emergence: when does the gap become visible? (y09) — Empirical

![y09](../figures/clay_ym/y09.png)

Signal-to-noise of the 0++ correlator (β = 6, 16³) falls by about a factor e^(−m) per step, slightly faster
than the naive constant-noise estimate: it is above 3 only up to t = 3. The gap estimate first excludes
zero at 3σ after N ≈ 160 measurements and settles to its final value only after a few thousand. In the
language of the emergence study (docs/research/EMERGENCE.md): the gap is a long-distance property, but on the
lattice it must be read off at short distances (t ≲ 4a) before the noise wins, which is why lattice gap
measurements need large statistics and good operators, and why they can never by themselves exclude a tiny
gap far below the resolution.

## 4. What a lattice gap does and does not say about the Clay problem

* **Does:** gives strong, reproducible numerical evidence that SU(2) gauge theory (2+1D here; 3+1D in the
  literature) has a gap that stays finite in physical units (m/√σ ≈ 4.7 here) as a → 0, and that this is
  special to confining theories (U(1) Coulomb phase: no gap).
* **Does not:** (1) prove the continuum limit exists — we use three lattice spacings, a proof needs all;
  (2) control the infinite-volume limit — we use one box per β; (3) cover 4D properly — our 4D runs are
  tiny; (4) give anything like the Osterwalder–Schrader/Wightman construction the problem asks for;
  (5) exclude a gap that is much smaller than our statistical resolution (≈ 2 % of m at β = 7.5).
  Monte Carlo errors are statistical statements about finite samples, not bounds.
* The proven gap results (Osterwalder–Seiler strong coupling; Göpfert–Mack 3D U(1)) work where the theory is
  far from a continuum limit or where the mechanism (monopole plasma) is understood. Extending a gap proof to
  weak coupling in 4D non-abelian theory, uniformly in the lattice spacing, is the open core of the problem.

## 5. Reproduce

```
python -c "from nprime import clay_ym as Y; Y.run('out/ym')"          # full, one core
python -c "from nprime import clay_ym as Y; Y.run('out/ymq', quick=True)"
python -m pytest -q tests/test_clay_ym.py
```

## References

* A. Jaffe, E. Witten (2000), *Quantum Yang–Mills theory*, Clay Mathematics Institute problem description.
* K. G. Wilson (1974), Confinement of quarks, Phys. Rev. D 10, 2445.
* M. Creutz (1980), Monte Carlo study of quantized SU(2) gauge theory, Phys. Rev. D 21, 2308.
* A. D. Kennedy, B. J. Pendleton (1985), Improved heat bath method for Monte Carlo calculations in lattice gauge theories, Phys. Lett. B 156, 393.
* F. R. Brown, T. J. Woch (1987), Overrelaxed heat-bath and Metropolis algorithms for accelerating pure gauge Monte Carlo calculations, Phys. Rev. Lett. 58, 2394.
* M. Albanese et al. (APE Collaboration) (1987), Glueball masses and string tension in lattice QCD, Phys. Lett. B 192, 163.
* M. Lüscher, K. Symanzik, P. Weisz (1980), Anomalies of the free loop wave equation in the WKB approximation, Nucl. Phys. B 173, 365; M. Lüscher (1981), Nucl. Phys. B 180, 317.
* M. J. Teper (1998), SU(N) gauge theories in 2+1 dimensions, Phys. Rev. D 59, 014512 (hep-lat/9804008).
* K. Osterwalder, E. Seiler (1978), Gauge field theories on a lattice, Ann. Phys. 110, 440.
* A. M. Polyakov (1977), Quark confinement and topology of gauge groups, Nucl. Phys. B 120, 429.
* M. Göpfert, G. Mack (1982), Proof of confinement of static quarks in 3-dimensional U(1) lattice gauge theory for all values of the coupling constant, Commun. Math. Phys. 82, 545.
* A. H. Guth (1980), Existence proof of a nonconfining phase in four-dimensional U(1) lattice gauge theory, Phys. Rev. D 21, 2291.
* J. Fröhlich, T. Spencer (1982), Massless phases and symmetry restoration in abelian gauge theories and spin systems, Commun. Math. Phys. 83, 411.
* T. Bałaban (1984–1989), series on renormalization group approach to lattice gauge field theories, Commun. Math. Phys.
* G. Arnold, B. Bunk, T. Lippert, K. Schilling (2003), Compact QED under scrutiny: it's first order, Nucl. Phys. B (Proc. Suppl.) 119, 864.
* J. Fingberg, U. Heller, F. Karsch (1993), Scaling and asymptotic scaling in the SU(2) gauge theory, Nucl. Phys. B 392, 493.
* G. S. Bali, K. Schilling, C. Schlichter (1995), Observing long colour flux tubes in SU(2) lattice gauge theory, Phys. Rev. D 51, 5165.
* G. Parisi (1984), The strategy for computing the hadronic mass spectrum, Phys. Rep. 103, 203; G. P. Lepage (1989), TASI lectures (signal-to-noise).
* S. Chatterjee (2019), Yang–Mills for probabilists, in *Probability and Analysis in Interacting Physical Systems*, Springer.

Numbers: [`docs/results/clay_ym.json`](../results/clay_ym.json).
