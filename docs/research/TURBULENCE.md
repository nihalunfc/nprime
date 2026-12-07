# Study T2: Kolmogorov's intermittency problem, tested on data

N Prime study, 7 December 2026. Nihal Vellaramkallingal Sulaiman, Independent Researcher.
Code: `nprime turbulence --work DIR --out DIR` (`nprime/turbulence/`). `--quick` runs a 32³ check in about 30 s.
Numbers: [`docs/results/turbulence/results.json`](../results/turbulence/results.json). Figures: `docs/figures/turbulence/t01`–`t09`.

## The open problem

Kolmogorov (1941, "K41") predicted that the velocity difference across a distance r in a turbulent
flow has moments S_p(r) = ⟨|δu(r)|^p⟩ ∝ r^{ζ_p} with ζ_p = p/3. Experiments since the 1970s show
ζ_p bends below p/3 for large p: the flow is *intermittent*, with rare violent events at small scales.
Nobody has derived the true ζ_p from the Navier–Stokes equations. Many models give formulas
(Kolmogorov 1962 log-normal, the β-model, the p-model, She–Lévêque 1994, log-Poisson), and each
has free or fixed parameters. This study asks four things with data: (1) what are the exponents in
two independent simulations, (2) which models survive, (3) can a model be tested somewhere other than
the inertial range it was fitted to, and (4) do entropy, emergence, network and geometry views add
anything that the exponents miss.

Labels used below: **Established** (textbook result, reproduced here as a check), **Measured**
(computed here, could change with more data), **Replication** (someone published it first; we
reproduce it independently), **New here** (we found no prior source; still to be checked by
specialists), **Negative** (the idea was tested and did not work).

## Data

| Dataset | What it is | Re_λ | Grid | Snapshots |
|---|---|---|---|---|
| NREL OEDI "Multiple Scalar Mixing" | Public DNS of forced isotropic turbulence with passive scalars, Yellapantula, Perry & Mueller (2026), CC BY 4.0, [data.openei.org/submissions/8763](https://data.openei.org/submissions/8763), files `s3://oedi-data-lake/3c-scalar-mixing/run_0000.h5` | 91 (85–95) | 256³, k_max η = 1.03 | 7 (t = 0 … 0.3, about 2.7 large-eddy times; the velocity field is the same in all 27 run files) |
| Own DNS 128³ | Pseudo-spectral Navier–Stokes, constant-power forcing at k ≤ 2.5, 2/3 dealiasing (`nprime/turbulence/dns.py`) | 83 | 128³, k_max η = 1.06 | 8, one per time unit (≈ 0.5 large-eddy time apart) |
| Own DNS series | Same code at 8 viscosities | 4 to 40 | 48³–96³, k_max η ≥ 2.3 | 41 per run |
| Sabra shell model | L'vov et al. (1998), 10–31 shells, ν = 0.3 … 10⁻⁹ (`sabra.py`) | Re = 1/ν up to 10⁹ | — | 2·10⁵ samples per run |

The Johns Hopkins Turbulence Database (the usual public source) is not reachable from the cloud machine
this ran on, so the NREL files were read directly from Amazon S3 with HTTP range requests, about 200 MB per
snapshot. Nothing is committed: `nprime turbulence` re-downloads into `--work`.

Exponents use extended self-similarity (ESS, Benzi et al. 1993): log S_p against log S_3 over
10 η ≤ r ≤ 0.8 L, which sets ζ_3 = 1. Error bars are the spread across snapshots divided by √n; the
snapshots are about half a large-eddy time apart, so these errors are somewhat optimistic.

## Results

### 1. Flow checks (Established) — figure t01

Both DNS have a short k^{−5/3} range. The 4/5 law −S_3 = (4/5) ε r reaches 0.88 of its exact value in our
DNS and 0.56 in the NREL field. At Re_λ ≈ 90 no simulation reaches 1; the NREL value is lower probably
because its forcing and the slow growth of its energy (u_rms 9.7 → 10.2 over the record) are not those of
our constant-power forcing.

### 2. The exponents (Measured) — figure t02

| p | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| NREL, longitudinal | 0.357 | 0.690 | 1 | 1.287 | 1.551 | 1.795 | 2.020 | 2.226 |
| Own DNS, longitudinal | 0.358 | 0.691 | 1 | 1.285 | 1.549 | 1.793 | 2.018 | 2.225 |
| NREL, transverse | 0.390 | 0.720 | 1 | 1.235 | 1.431 | 1.592 | 1.721 | 1.820 |
| Own DNS, transverse | 0.391 | 0.721 | 1 | 1.234 | 1.430 | 1.593 | 1.728 | 1.839 |
| Sabra, Re = 10⁹ | 0.400 | 0.724 | 1.005 | 1.259 | 1.494 | 1.718 | 1.935 | 2.148 |
| K41 | 0.333 | 0.667 | 1 | 1.333 | 1.667 | 2 | 2.333 | 2.667 |
| She–Lévêque | 0.364 | 0.696 | 1 | 1.280 | 1.538 | 1.778 | 2.001 | 2.211 |

Two codes that share nothing (different forcing, grid, time stepping, authors) agree on every longitudinal
exponent to within 0.003, and on the transverse ones to within 0.02. At this Reynolds number the transverse
exponents are clearly more intermittent than the longitudinal ones (ζ_6 = 1.59 against 1.79). That split is
**Established** at moderate Re (e.g. Chen et al. 1997; Iyer, Sreenivasan & Yeung 2020 discuss whether it survives
at high Re).

### 3. Model scoreboard — figure t03

rms error over p = 1…8 (lower is better; fitted parameters in brackets):

| Model | NREL L | NREL T | Own L | Own T | Sabra 10⁹ |
|---|---|---|---|---|---|
| K41 (none) | 0.209 | 0.408 | 0.211 | 0.401 | 0.262 |
| K62 log-normal (μ) | 0.005 (0.20) | 0.027 (0.41) | 0.007 (0.21) | 0.032 (0.41) | 0.028 |
| She–Lévêque (none) | 0.012 | 0.187 | 0.011 | 0.181 | 0.045 |
| log-Poisson (β, C) | 0.005 | 0.007 | 0.004 | 0.000 | 0.004 |
| β-model (D) | 0.085 | 0.191 | 0.106 | 0.196 | 0.049 |
| p-model (p₁) | 0.008 (0.70) | 0.027 (0.78) | 0.007 (0.70) | 0.020 (0.78) | 0.017 |

**Measured.** K41 and the β-model fail everywhere. The fixed She–Lévêque formula is good for the longitudinal
exponents (0.01), poor for the transverse ones, and misses Sabra at high orders. One-parameter models (K62,
p-model) fit the longitudinal data; only the two-parameter log-Poisson family fits all five sets.

**Negative (geometry from exponents).** In log-Poisson models the parameter C is the codimension of the most
intense structures (She–Lévêque take C = 2: vortex filaments). With p ≤ 8 the data cannot measure it: for the
longitudinal exponents C = 2 and C = 3 fit equally well (χ² = 1.1 and 0.4 for 8 points, own DNS), because C and β
trade off. Only the transverse exponents reject sheets (C = 1, χ² = 21–29). So the "shape" in the model has to be
measured directly (section 7).

### 4. Sabra across Reynolds numbers — figure t04

**Measured / Replication.** As Re = 1/ν goes from 10³ to 10⁹ the Sabra exponents settle (ζ_1: 0.450 → 0.400,
ζ_6: 1.754 → 1.718); the converged values agree with the published ones (ζ_4 ≈ 1.26, ζ_6 ≈ 1.71; L'vov et al.
1998). The anomaly μ_6 = 2 − ζ_6 is already 0.25 when the inertial range is only three shells long. Intermittency
does not need a long cascade to appear.

### 5. The bridge test: the inertial exponents predict the dissipation range — figure t05 (left)

The multifractal picture links the inertial exponents to how gradient statistics grow with Reynolds number
(Paladin & Vulpiani 1987; Nelkin 1990; Benzi et al. 1991 for shell models): each local scaling exponent h has its own
dissipation scale η_h ∝ Re^{−1/(1+h)}, so the gradient flatness grows as Re^χ with

χ = −[m(4) − 2 m(2)],  m(q) = min_h [q(h − 1) + C(h)] / (1 + h),  C(h) = Legendre transform of ζ_p.

There is no free parameter once a model for ζ_p is chosen, but the result depends on ζ_p beyond the measured
orders, so different models that fit p ≤ 8 equally well can predict different χ.

| | χ (Sabra gradient flatness ∝ Re^χ) |
|---|---|
| Measured (10 viscosities, 10³ ≤ Re ≤ 10⁹) | **0.230 ± 0.011** |
| log-Poisson, fitted to ζ_p (p ≤ 8) | 0.233 |
| p-model | 0.221 |
| K62 log-normal | 0.207 |
| She–Lévêque | 0.181 |

**Replication with an added discriminator.** The prediction itself is the classic multifractal one (Benzi et al.
1991 tested it on the GOY shell model). What we add is that it separates models the inertial fit cannot: the
fitted log-Poisson curve predicts the dissipation-range growth to 1%, She–Lévêque misses by 4 standard errors and
K62 by 2. In the DNS the same formula, with the NREL exponents, predicts flatness ∝ Re_λ^{0.33–0.36}; our DNS points
span only Re_λ 15–91 and give 0.19, below every model, which is expected so close to the onset (section 6). A test
at Re_λ > 200 is needed and is listed as next work.

### 6. Where intermittency switches on — figure t05 (right)

**Measured, comparable to a published result.** In our DNS series the flatness of ∂u/∂x is below the Gaussian value 3
at Re_λ = 4 (2.58, the flow is a few forced modes) and crosses 3 at **Re_λ ≈ 6.6**; the skewness grows from 0 to
−0.45 over the same range. Above that point both keep rising toward the values of the two Re_λ ≈ 90 fields
(flatness 4.7–4.8, skewness −0.48 to −0.50). Yakhot & Donzis (PRL 119, 044501, 2017) found the same kind of
transition from Gaussian to anomalous derivative statistics at Reynolds numbers of order ten in a random-force
stirred flow. In Sabra, the gradient flatness passes 3 between 1/ν = 10 and 30, when the cascade has two or three
active shells. In N Prime's emergence language: the onset is a single small number, and nothing about it
waits for a long inertial range.

### 7. Geometry: what shape are the violent events? — figure t08

**Established (reproduced).** We cut out every connected region where the enstrophy (vorticity squared) or the
dissipation exceeds 8 or 16 times its mean and measured its shape from its inertia tensor. Intense vorticity is
**tube-like** (line-likeness 1 − λ₂/λ₁ = 0.89–0.93), intense dissipation is **sheet-like** (flatness
1 − λ₃/λ₂ = 0.85–0.89), the classic picture of vortex tubes wrapped in strain sheets (Siggia 1981; She, Jackson &
Orszag 1990). This is the physical meaning of She–Lévêque's C = 2 (filaments). The exponents alone cannot confirm
it at this Reynolds number (section 3), but the field shows it directly.

### 8. Entropy view — figure t06

**Measured, new here as far as we found.** The relative entropy (Kullback–Leibler divergence) of the increment PDF
from a Gaussian with the same variance falls from 0.03 nats at r = 2η to 0.001 at the box scale. Against the
excess flatness F − 3 it follows a power law with exponent **0.97 (DNS) and 0.96 (Sabra inertial shells)**, so
relative entropy is close to *proportional* to F − 3, with prefactors 0.018 (DNS) and 0.029 (Sabra). Castaing's
log-normal scale mixture, the standard model for these PDFs, gives KL ∝ (F − 3)² at weak intermittency and lies
a factor 2–4 below the data. **Hypothesis:** in DNS much of the gap is skewness (a Gram–Charlier estimate S²/12 ≈ 0.015
for S ≈ −0.45, which Castaing's symmetric mixture omits); Sabra's real parts are symmetric, so there the excess must
come from the shape of the amplitude distribution. Not yet a law.

### 9. Network view — figure t07

**Negative.** We built horizontal visibility graphs (Luque et al. 2009) of 192 line cuts per snapshot, for the velocity
and for the log-dissipation, and compared them with surrogates that keep the power spectrum but randomise phases (no
intermittency). The degree distributions differ by a total-variation distance of only 0.03 (velocity) and 0.05–0.07
(log-dissipation); the mean degrees agree to 1%. The intermittent signal has 2–3 times more nodes with degree ≥ 10,
but this is a tail of 0.3% of nodes. The visibility graph mostly sees the spectrum, not the intermittency, so it is
not a useful new handle on the anomaly.

### 10. Does the cascade remember? — figure t09

**Measured.** In Sabra the log-multipliers w_n = ln(|u_{n+1}|/|u_n|) of neighbouring steps are
anti-correlated (r = −0.21 to −0.35) and share 0.14–0.26 bits of mutual information (shuffle baseline 0.002 bits).
Random-cascade models (K62, p-model, log-Poisson) assume independent multipliers; multiplier statistics were first
measured in experiments by Chhabra & Sreenivasan (1992). The models still fit ζ_p, so the one-step memory seen here
changes the prefactors more than the exponents. **Hypothesis**, to be checked on the DNS fields.

## What survives

1. Two independent DNS agree on the anomalous exponents to 0.003, a clean reproducibility check on public data.
2. Exponents up to p = 8 cannot tell the models apart well; the **bridge to the dissipation range can**. In Sabra the
   free log-Poisson model passes (0.233 against 0.230 ± 0.011), She–Lévêque and K62 fail.
3. Intermittency switches on at **Re_λ ≈ 6.6** in forced DNS and with two or three active shells in Sabra.
4. **Relative entropy ∝ (F − 3)**, not (F − 3)², in DNS and Sabra alike: a measured relation Castaing's model does not give.
5. Negative results: visibility graphs do not see intermittency beyond the spectrum; ζ_p (p ≤ 8) cannot measure the
   codimension of the intense structures.

None of this solves the intermittency problem. The study gives a reproducible pipeline on public data and two
sharp, cheap tests (the bridge, the entropy–flatness relation) that any new theory of ζ_p should pass.

## Next

- Run the bridge test in DNS above Re_λ = 200 (JHTDB isotropic 1024³/4096³ from a machine that can reach it, or the
  BLASTNet forced-HIT sets at Re_λ 390/650).
- Relative entropy vs flatness on experimental data (atmospheric surface layer, Modane wind tunnel).
- Measure multipliers in the DNS fields and test a cascade model with one-step memory.

## References

Benzi R., Biferale L., Paladin G., Vulpiani A., Vergassola M. (1991) Multifractality in the statistics of the velocity gradients in turbulence, PRL 67, 2299.
Benzi R., Ciliberto S., Tripiccione R., Baudet C., Massaioli F., Succi S. (1993) Extended self-similarity in turbulent flows, PRE 48, R29.
Chhabra A. B., Sreenivasan K. R. (1992) Scale-invariant multiplier distributions in turbulence, PRL 68, 2762.
Castaing B., Gagne Y., Hopfinger E. J. (1990) Velocity probability density functions of high Reynolds number turbulence, Physica D 46, 177.
Chen S., Sreenivasan K. R., Nelkin M., Cao N. (1997) Refined similarity hypothesis for transverse structure functions, PRL 79, 2253.
Dubrulle B. (1994) Intermittency in fully developed turbulence: log-Poisson statistics and generalized scale covariance, PRL 73, 959.
Frisch U. (1995) Turbulence: the legacy of A. N. Kolmogorov, Cambridge.
Iyer K. P., Sreenivasan K. R., Yeung P. K. (2020) Scaling exponents saturate in three-dimensional isotropic turbulence, PRFluids 5, 054605.
Kolmogorov A. N. (1941) Dokl. Akad. Nauk SSSR 30, 301; (1962) JFM 13, 82.
L'vov V. S., Podivilov E., Pomyalov A., Procaccia I., Vandembroucq D. (1998) Improved shell model of turbulence, PRE 58, 1811.
Luque B., Lacasa L., Ballesteros F., Luque J. (2009) Horizontal visibility graphs: exact results for random time series, PRE 80, 046103.
Meneveau C., Sreenivasan K. R. (1987) Simple multifractal cascade model for fully developed turbulence, PRL 59, 1424.
Nelkin M. (1990) Multifractal scaling of velocity derivatives in turbulence, PRA 42, 7226.
She Z.-S., Jackson E., Orszag S. A. (1990) Intermittent vortex structures in homogeneous isotropic turbulence, Nature 344, 226.
She Z.-S., Lévêque E. (1994) Universal scaling laws in fully developed turbulence, PRL 72, 336.
Yakhot V., Donzis D. A. (2017) Emergence of multiscaling in a random-force stirred fluid, PRL 119, 044501.
Yellapantula S., Perry B., Mueller M. (2026) Multiple Scalar Mixing [data set], OEDI/NREL, https://data.openei.org/submissions/8763.
