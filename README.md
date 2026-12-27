# N Prime: A Visual Atlas of the Primes

**Nihal Sulaiman** · research project · [nihalsulaiman.com/n-prime](https://nihalsulaiman.com/n-prime/) · code MIT, figures CC BY 4.0

N Prime is a visual fault analysis of prime-number formulas. Every major prime formula or method is run on the same verified data and drawn in the same visual grammar, so the picture shows **where and why each one fails**. The project uses mathematics (number theory, analytic estimates), physics (diffraction, random-matrix theory), data analysis (hypothesis tests on billions of primes) and machine learning. Its final phase designs new equations from the faults it finds.

This repository is the open tool behind the study. Anyone can run it locally to regenerate every figure in the paper, and to export their own images, GIFs, videos and wallpapers.


<p align="center"><img src="docs/atlas/ulam_euler.jpg" width="32%"> <img src="docs/atlas/polar_200k.jpg" width="32%"> <img src="docs/atlas/sacks_euler.jpg" width="32%"></p>

## Prime Atlas: make your own images, GIFs, videos and wallpapers

**Download ready-made renders** from the [latest release](https://github.com/nihalunfc/nprime/releases/latest): 4096 px stills, 4K, ultrawide and phone wallpapers, GIFs and 1080p MP4s, or the whole pack as one zip. Free to use with credit (CC BY 4.0).

**Or make your own at any size:**

```bash
pip install git+https://github.com/nihalunfc/nprime      # Python 3.10+; ffmpeg on PATH for MP4/WebM
nprime list                                              # every scene, animation, preset, theme and overlay
nprime wallpaper sacks --preset iphone --out wall.png    # 4k, 1440p, 1080p, ultrawide, macbook, 8k, iphone, android, ipad, square, instagram, or WxH
nprime render twins --size 4096 --out twins.png          # twin primes in gold on the Ulam spiral
nprime render gaussian --size 3840x2160 --theme aurora --out gaussian.png
nprime animate sacks-grow --out sacks.mp4                # or .gif / .webm
nprime pack --out my-pack/                               # the whole release pack (about 2 min)
```

| Stills | Animations |
|---|---|
| `ulam` (with `--overlay euler`, `legendre`, `fung_ruby`, `euler79`), `twins`, `sacks`, `polar`, `hex`, `wheel`, `gaussian`, `density` | `polar-zoom`, `sacks-grow`, `ulam-grow`, `explicit` (π(x) rebuilt from zeta zeros) |

Themes: `night`, `paper`, `aurora`. Every export carries a small `N Prime · nihalsulaiman.com` mark at 18% opacity, about 1.5% of the image height, placed in the emptiest corner so it never covers the pattern (`--corner` to choose). The credit is also written into the file metadata. `--academic` drops the visible mark and keeps the metadata, for papers.

## Install

```bash
pip install git+https://github.com/nihalunfc/nprime      # Python 3.10+
# optional: ffmpeg on PATH for MP4/WebM export
```

## Use

```bash
nprime count 1e10                               # π(10^10) = 455,052,511 in ~3 s
nprime verify --upto 1e12                       # check every π(10^k) against OEIS A006880
nprime render ulam --size 4096 --overlay euler --out ulam.png
nprime render polar --n 200000 --out polar.png
nprime wallpaper sacks --preset iphone --out wall.png      # 4k, 1440p, 8k, iphone, android, ipad, ...
nprime animate polar-zoom --out zoom.mp4                   # or .gif / .webm
nprime animate explicit --out explicit.gif                 # π(x) rebuilt from zeta zeros
nprime score                                    # formula fault table
nprime atlas --out atlas/                       # rebuild every phase-1 figure and result
nprime atlas2 --out atlas/ --upto 1e12          # phase 2a: twins, gaps, races, Goldbach (about 10 min)
nprime atlas3 --out atlas/ --upto 1e13 --work /tmp/w3   # phase 2b: past 10^12 (about 2.5 h on 4 cores)
nprime creative --out creative/                 # phase 2b: new angles, time, nature, constants (about 4 min)
nprime gallery --out gallery/                   # the explained web gallery: labelled, colour-coded figures (about 20 s)
nprime bench --out bench/                       # Phase 5: N Prime Bench, tasks G C N K, every baseline (about 4 min)
nprime candidates --out candidates/             # Phase 5: N Prime's own candidate equations N1-N4 (about 6 min)
nprime resist --out resist/                     # Phase 7C: why the primes resist a single useful formula (about 3.5 min)
nprime opn --out opn/                           # Odd perfect numbers: spoofs to 2.25e18, odd n to 1e11, abundancy near 2 (about 35 min; --quick 10 s)
nprime constants --out constants/               # Phase 6: constants and primes, formula search vs random baseline (about 15 s)
nprime emergence --out emergence/               # Side study: group size where emergence begins (about 25 min; --quick 15 s)
nprime navier --out navier/                     # Side study: does viscosity stop a model blow-up? (CLM family, Hou-Luo wall model, Taylor-Green; ~40 min; --quick 15 s)
nprime emergence-real --cache data/ --out er/   # The onset rule on real data: fireflies, neurons (downloads ~1.2 GB to the cache, ~8 min)
nprime turbulence --work turb/ --out tb/    # Study K1: Kolmogorov intermittency on public DNS (NREL OEDI, ~1.4 GB to --work), own DNS, Sabra shell model (pip install .[turb]; hours on 4 cores)
nprime meaning --out meaning/                   # Phase 7M: meanings for maths with no known use (about 6 min; --quick 15 s)
nprime turing --out turing/                     # Study T2: when Turing patterns appear robustly (about 25 min; --quick 15 s)
nprime collatz --out collatz/                   # Study C: Collatz (3x+1) as an emergent system (about 5 min; --quick 10 s)
nprime ramanujan --out ramanujan/               # Phase 7: Ramanujan's open ends + maths without a known use, 56 checks (about 30 s)
nprime kerala --out kerala/                     # Phase 7: Kerala school, Madhava's corrections at every depth, Euler's product to 1e11 (about 5 min)
nprime zetaphys --out zetaphys/                 # Phase 6 K5: where zeta values / Euler products over primes enter physics (about 5 s)
nprime zetanuclear --out zeta_nuclear/          # Study Z1: Riemann zeros vs real nuclear spectra, GOE/GUE/Poisson, calibrated (about 13 min; downloads public data)
nprime nature --out nature/                     # Phase 7A: primes from natural systems, reverse-engineered, + candidate N6 (about 1 min)
nprime primeuses --out uses/                    # Phase 7B: where primes do physical work: networks, neural wiring, diffusers, telescopes (about 4 min)
```

```python
from nprime.sieve import prime_pi, primes_between
from nprime import scenes
from nprime.export import save_png
save_png(scenes.ulam(2048, 2048, overlay="euler"), "ulam.png")
```

Every export carries a small, low-opacity `N Prime · nihalsulaiman.com` mark in its emptiest corner, and the same credit in file metadata. `--academic` keeps only the metadata credit, for papers.

## What is inside

| Module | What it does |
|---|---|
| `nprime.sieve` | Segmented, odd-only, parallel sieve of Eratosthenes in Numba; exact π(x) in constant memory; deterministic 64-bit Miller–Rabin |
| `nprime.store` | `NPRIME01` gap-byte store (1 byte per prime) with SHA-256 manifest |
| `nprime.formulas` | Plug-ins for the taxonomy: prime-rich polynomials, Jones–Sato–Wada–Wiens, Mills, Willans, Rowland, Mersenne, Fermat, x/ln x, Legendre, li, Riemann R, Lucy/Legendre exact counting, Riemann's explicit formula over zeta zeros, Hardy–Littlewood |
| `nprime.harness` | One scoring harness: coverage, purity, cost, first failure |
| `nprime.experiments` | Tests of the proposal's hypotheses H2–H6 and the prime structure factor |
| `nprime.layouts`, `render`, `scenes` | Ulam, Sacks, polar (p, p), hexagonal, grids, wheels; splat or density rendering that scales to billions of points |
| `nprime.constants` | Phase 6: constants catalogue (CODATA 2022, PDG 2024), proven prime products, QED series, running couplings, formula search with a random-constant null and Holm correction ([write-up](docs/research/CONSTANTS.md)) |
| `nprime.bench` | Phase 5: N Prime Bench (NPB-1): held-out tasks for generators, counting, the n-th prime and prime constants, formula-track rules, ML baselines, Kaggle package ([write-up](docs/research/BENCH.md)) |
| `nprime.practical` | Phase 7D: N6 benchmarked in real systems: 4G/5G Zadoff–Chu lengths, cost of a wrong call, radar pulse trains, multi-PRF range (CRT), zeta-chirp sonar ([write-up](docs/research/PRACTICAL.md)) |
| `nprime.nature`, `nprime.prime_uses` | Phase 7: natural systems reverse-engineered (X1–X6, N6) and prime-built physical systems vs alternatives (X7–X13) ([write-up](docs/research/NATURE.md)) |
| `nprime.resist` | Phase 7C: why the primes resist a single useful formula: exact formulas and their circularity, addition vs multiplication, polynomial trap, Cramér model, parity problem, test vs factor timings ([write-up](docs/research/RESIST.md)) |
| `nprime.opn`, `nprime.opn_figs` | Odd perfect numbers: Descartes-type spoofs (parity lemma, every odd square to 2.25e18), Tóth's set S, pseudo-prime exponents 2–8, negative bases, abundancy near 2, near-miss mechanism ([pre-registration](docs/research/OPN_PREREG.md), [write-up](docs/research/OPN.md)) |
| `nprime.candidates` | Phase 5: candidate equations N1–N4 (optimised quadratics, damped explicit formula, nth-prime locator, gap-coded prime constant), each scored against the classics ([write-up](docs/research/CANDIDATES.md)) |
| `nprime.ns_models` | Side study: Navier–Stokes blow-up probe. Pseudo-spectral solvers for the generalised CLM family, the Hou–Luo wall model and the 3D Taylor–Green vortex; scale-exponent fits, viscous arrest law, spectral entropy ([write-up](docs/research/NAVIER_STOKES.md), [paper draft](docs/paper/navier-stokes/)) |
| `nprime.emergence` | Side study: at what group size does a collective behaviour appear (percolation, Kuramoto with four frequency layouts, Watts cascades, Erdős–Kac to 10¹⁸), the twin test and the rule N* ≈ C ε^−(2β+γ) ([write-up](docs/research/EMERGENCE.md)) |
| `nprime.emergence_real` | The onset rule against real data: firefly groups N = 1 to 20, mouse cortex awake vs asleep (twin test and floor correction), committed-minority tipping, power-grid noise ([write-up](docs/research/EMERGENCE_REAL.md)) |
| `nprime.turbulence` | Study K1: structure-function exponents on public and own DNS, six intermittency models, the multifractal bridge test, onset of intermittency, entropy / visibility-graph / geometry views ([write-up](docs/research/TURBULENCE.md)) |
| `nprime.meaning` | Phase 7M: nine tests that give "useless" maths a meaning through emergence, networks and entropy: Monster module thermalises at level 18 vs 11,239 for free bosons, Banach–Tarski rotations stay under the Ramanujan bound, Legendre linking matrix of primes, p-adic logarithmic clock, octonion bracketing, sporadic-group networks, irregular primes, Goodstein, Sato–Tate onset for tau ([write-up](docs/research/MEANING.md)) |
| `nprime.turing` | Study T2: Turing robustness. Random-kinetics atlas (2 and 3 species, noise-driven peaks, 10% jitter and a margin law), noisy Brusselator onset size Ω* ∝ ε^−(2β+γ_eff) predicted from the Laplacian spectrum, frozen heterogeneity tolerance, subcritical onset on networks ([write-up](docs/research/TURING.md)) |
| `nprime.collatz` | Study C: Collatz as an emergent system. 3x+1 to 10⁹, the family T_θ (3x+1, 5x+1, 7x+1 at θ = 3/2, 5/2, 7/2) with threshold θ = 2 and the Lundberg escape law, cycle births at every 2^(L/a), parity entropy, the inverse tree as a network. No proof claimed ([write-up](docs/research/COLLATZ.md)) |
| `nprime.ramanujan` | Phase 7: 33 Ramanujan items (proven / open / false / RH-conditional, and whether anyone knows why), 14 structures with no known use (exotic spheres, moonshine, E8…), unexpected finds incl. a measured emergence onset ([write-up](docs/research/RAMANUJAN.md)) |
| `nprime.nuclear` | Study Z1: Odlyzko's zeros (to height 10²²) vs s-wave neutron resonances of 31 even-even nuclei (ENDF/B-VIII.1, JENDL-5, JEFF-4.0): spacing, Σ², Δ₃, gap ratio and Porter–Thomas widths, each calibrated on same-length β-ensemble sequences ([write-up](docs/research/ZETA_NUCLEAR.md)) |
| `nprime.hodge` | Clay track H1: the Hodge conjecture computed on explicit families: exact Hodge classes of Fermat varieties (validated 12/12 against published values), atom length A(d) by Hilbert bases, Tate classes mod p, diagonal K3 Picard numbers, exceptional classes on cyclotomic CM abelian varieties; `nprime hodge --out DIR` ([write-up](docs/research/HODGE.md), [paper](docs/paper/hodge/)) |
| `nprime.zeta_physics` | Phase 6 K5: catalogue of 26 places prime-built numbers enter physics (blackbody, Casimir, Bose–Einstein, BCS, QED, dimers…), each labelled theorem / law / theory / model / analogy and checked three ways ([write-up](docs/research/ZETA_PHYSICS.md)) |
| `nprime.arrow` | Study T1: time, entropy, structure and observation. 12 experiments (bit-reversible gas, cat-map recurrence set by primes, Jarzynski/Crooks, Ising order and entropy budget, observer resolution, decoherence, measurement limits, emergence with N, primon gas, entropy of prime gaps to 10¹⁸ and the limit D = 0.1004119 bits, = Kerr's κ − ln 2) ([write-up](docs/research/TIME_ENTROPY.md)) |
| `nprime.gapentropy` | Study T1c: entropy deficit of prime gaps. D to 30 digits, limit theorem for the Hardy–Littlewood model, three-point model, exact windows to 10³⁰ (sieve + strong BPSW), `nprime gapentropy` ([write-up](docs/research/GAP_ENTROPY.md)) |
| `nprime.cosmo` | Study C1: Einstein's Λ, Boltzmann's entropy and the Hubble tension. Six dark-energy models (ΛCDM, wCDM, w0wa, holographic, Tsallis/Barrow, sign-switching Λ) fitted to Pantheon+SH0ES (full covariance), DESI DR2 BAO and Planck distance priors; horizon-entropy ledger and futures, `nprime cosmo` ([write-up](docs/research/COSMOLOGY.md)) |
| `nprime.bosesaha` | Study B1: Bose and Saha counting in the integers. Exact Ω/ω/exponent statistics to 10¹⁰, condensation of prime factors into 2 (occupation 2/(p−2), scaling in x/2^k), Saha ladder, Fermi sea of squarefree numbers, partitions, NIST ionisation-energy tests, `nprime bosesaha` ([write-up](docs/research/BOSE_SAHA.md), [paper](docs/paper/bose-saha/)) |
| `nprime.paper_gapentropy` | Figures and tables for the T1c paper, `nprime gapentropy-paper` ([paper](docs/paper/gap-entropy/)) |
| `nprime.rzeros` | Study Z2: entropy and fine statistics of Riemann zero spacings at 10⁴–10¹² (own Riemann–Siegel solver + Arb), finite-height constant κ, Lehmer pairs, gap ratio, `nprime rzeros` / `nprime rzeros-paper` ([write-up](docs/research/ZERO_ENTROPY.md), [paper](docs/paper/zero-entropy/)) |
| `nprime.pillai` | Study P8: Pillai's conjecture with data. Census of c = a^x − b^y, counting law across 16 exponent pairs to 10⁴⁰, gap growth, occupancy and the Mordell local-density clustering of c ≤ 4·10⁸, Pillai's Waring condition, `nprime pillai` ([write-up](docs/research/PILLAI.md), [paper](docs/paper/pillai/)) |
| `nprime.entropic_time` | Study T1b: emergence of entropy-based time in a cavity model: history vs state entropy, entropy clocks, arrow from entropy production, entropy cost per tick ([write-up](docs/research/ENTROPIC_TIME.md)) |
| `nprime.entropic_next` | Study T1b next steps: closed-form spread of entropic time, quantum history states with records for any cavity, Lyapunov spectrum of an interacting gas, many-body clock with partial records |
| `nprime.paper_etime` | Figures for the T1b paper, `nprime etime-paper` ([paper](docs/paper/entropic-time/)) |
| `nprime.record_time` | Study T1c: record time (elapsed time = distinguishable instants = 1 + expected records), record-probability law, Loschmidt reversal with records ([draft paper](docs/paper/record-time/)) |
| `nprime.export` | PNG, GIF, MP4, WebM, wallpaper presets, watermark and metadata |

## Papers

All papers are open-access preprints on Zenodo (CC BY 4.0), author Nihal Vellaramkallingal Sulaiman ([ORCID 0009-0006-6065-5369](https://orcid.org/0009-0006-6065-5369)). The list with abstracts is at [nihalsulaiman.com/publications](https://nihalsulaiman.com/publications/).

- [How much time is there? Counting distinguishable instants in clocks, emergent systems and the primes](docs/paper/quantity-of-time/) (v1.6). DOI: [10.5281/zenodo.25179639](https://doi.org/10.5281/zenodo.25179639)
- [Does motion make time, or does time make motion? Order, duration and direction without a clock, the relativity of entropy, density versus order, and what survives at the Big Bang](docs/paper/origin-of-time/) (v2.1). DOI: [10.5281/zenodo.24982400](https://doi.org/10.5281/zenodo.24982400)
- [When is something emergent? One nat beyond the parts](docs/paper/emergence-theory/) (v2.3). DOI: [10.5281/zenodo.25178189](https://doi.org/10.5281/zenodo.25178189)
- [Entropy-based time in a minimal cavity universe](docs/paper/entropic-time/) (v1.2). DOI: [10.5281/zenodo.24951172](https://doi.org/10.5281/zenodo.24951172)
- [Where formulas for the primes fail](docs/paper/synthesis/) (v1.2). DOI: [10.5281/zenodo.24951174](https://doi.org/10.5281/zenodo.24951174)
- [The entropy deficit of prime gaps](docs/paper/gap-entropy/) (v1.1). DOI: [10.5281/zenodo.25178432](https://doi.org/10.5281/zenodo.25178432)
- [A one-parameter family of Collatz maps](docs/paper/collatz/) (v1.3). DOI: [10.5281/zenodo.24982315](https://doi.org/10.5281/zenodo.24982315)
- [How large must a crowd be? A twin test for the onset of emergence, a floor correction, and the role of how differences are laid out](docs/paper/emergence/) (v1.2). DOI: [10.5281/zenodo.24982325](https://doi.org/10.5281/zenodo.24982325)
- [Prime sizes in real signal-processing systems](docs/paper/practical/) (v1.2). DOI: [10.5281/zenodo.24982387](https://doi.org/10.5281/zenodo.24982387)
- [Primes in nature are a sieve or a resonance](docs/paper/nature/) (v1.2). DOI: [10.5281/zenodo.24982416](https://doi.org/10.5281/zenodo.24982416)
- [When does a deep sparse network start to learn? Light cones, a closed-form onset depth, coverage-predicted accuracy and the placement of inputs](docs/paper/onset/) (v1.1). DOI: [10.5281/zenodo.24982365](https://doi.org/10.5281/zenodo.24982365)
- [Hearing the Riemann zeros in class numbers](docs/paper/harish/) (v1.3). DOI: [10.5281/zenodo.24982343](https://doi.org/10.5281/zenodo.24982343)
- [Integers with many prime factors are a Bose–Einstein condensate](docs/paper/bose-saha/) (v1.2). DOI: [10.5281/zenodo.24982298](https://doi.org/10.5281/zenodo.24982298)
- [Kaprekar's routine and self numbers in every base](docs/paper/kaprekar/) (v1.2). DOI: [10.5281/zenodo.24982356](https://doi.org/10.5281/zenodo.24982356)
- [Six open problems around Ramanujan's work](docs/paper/ramanujan-open/) (v1.2). DOI: [10.5281/zenodo.24982424](https://doi.org/10.5281/zenodo.24982424)
- [Goldbach partition counts are sub-Poissonian](docs/paper/goldbach/) (v1.3). DOI: [10.5281/zenodo.24982336](https://doi.org/10.5281/zenodo.24982336)
- [Mādhava's correction terms at every depth](docs/paper/kerala/) (v1.2). DOI: [10.5281/zenodo.24982373](https://doi.org/10.5281/zenodo.24982373)
- [Riemann zeros and real nuclear spectra](docs/paper/zeta-nuclear/) (v1.2). DOI: [10.5281/zenodo.24982438](https://doi.org/10.5281/zenodo.24982438)
- [The entropy of Riemann zero spacings at finite height](docs/paper/zero-entropy/) (v1.4). DOI: [10.5281/zenodo.24982436](https://doi.org/10.5281/zenodo.24982436)
- [Why the chakravala is fast](docs/paper/chakravala/) (v1.4). DOI: [10.5281/zenodo.24982311](https://doi.org/10.5281/zenodo.24982311)
- [Hodge classes on Fermat varieties, diagonal K3 surfaces and cyclotomic CM abelian varieties](docs/paper/hodge/) (v1.4). DOI: [10.5281/zenodo.24982345](https://doi.org/10.5281/zenodo.24982345)
- [How sharply does a Turing pattern switch on? Onset-size laws under noise and frozen heterogeneity, a robustness law for random kinetics, and subcritical onset on networks](docs/paper/turing/) (v1.2). DOI: [10.5281/zenodo.24982428](https://doi.org/10.5281/zenodo.24982428)
- [Mathematics without a known use, put to physical tests](docs/paper/meaning/) (v2.0). DOI: [10.5281/zenodo.24982378](https://doi.org/10.5281/zenodo.24982378)
- [Odd perfect numbers through their near misses](docs/paper/odd-perfect/) (v0.3). DOI: [10.5281/zenodo.24982398](https://doi.org/10.5281/zenodo.24982398)
- [Testing the Mersenne and Fermat prime heuristics](docs/paper/mersenne-fermat/) (v1.3). DOI: [10.5281/zenodo.24982385](https://doi.org/10.5281/zenodo.24982385)
- [The Yang–Mills mass gap on small lattices](docs/paper/yang-mills/) (v1.2). DOI: [10.5281/zenodo.24982432](https://doi.org/10.5281/zenodo.24982432)
- [Einstein's constant, Boltzmann's entropy and the cosmic horizon](docs/paper/cosmology/) (v2.1). DOI: [10.5281/zenodo.24982319](https://doi.org/10.5281/zenodo.24982319)
- [Four Erdős problems by exhaustive computation](docs/paper/erdos/) (v1.4; the DOI holds v1.3). DOI: [10.5281/zenodo.24982333](https://doi.org/10.5281/zenodo.24982333)
- [Lehmer's totient problem](docs/paper/lehmer/) (v1.2). DOI: [10.5281/zenodo.24982370](https://doi.org/10.5281/zenodo.24982370)
- [Differences of perfect powers in data](docs/paper/pillai/) (v1.3). DOI: [10.5281/zenodo.24982412](https://doi.org/10.5281/zenodo.24982412)
- [How far is Legendre's conjecture from failing? Three independent routes](docs/paper/legendre/) (v1.2). DOI: [10.5281/zenodo.24982368](https://doi.org/10.5281/zenodo.24982368)
- [Prime gaps from the typical to the record](docs/paper/prime-gaps/) (v2.1). DOI: [10.5281/zenodo.24982414](https://doi.org/10.5281/zenodo.24982414)
- [The Birch and Swinnerton-Dyer conjecture in data](docs/paper/bsd/) (v2.0). DOI: [10.5281/zenodo.24982306](https://doi.org/10.5281/zenodo.24982306)
- [The abc conjecture by three routes](docs/paper/abc/) (v1.2). DOI: [10.5281/zenodo.24982290](https://doi.org/10.5281/zenodo.24982290)
- [Phase transitions in random constraint satisfaction](docs/paper/p-vs-np/) (v1.2). DOI: [10.5281/zenodo.24982406](https://doi.org/10.5281/zenodo.24982406)
- [Ranking intermittency models with a dissipation-range bridge test](docs/paper/turbulence/) (v1.2). DOI: [10.5281/zenodo.24982426](https://doi.org/10.5281/zenodo.24982426)
- [When does viscosity stop a model blow-up? A scale-exponent test on the Constantin–Lax–Majda family, the Hou–Luo wall model and the Taylor–Green vortex](docs/paper/navier-stokes/) (v1.3). DOI: [10.5281/zenodo.24982390](https://doi.org/10.5281/zenodo.24982390)
- [Does the arrow of time emerge in stages? One entropy budget from molecules to organisms](docs/paper/arrow-stages/) (v1.0). DOI: [10.5281/zenodo.25178119](https://doi.org/10.5281/zenodo.25178119)
- [Irreversible but poor in instants: the brain's count of distinguishable moments](docs/paper/time-dissipation/) (v1.0). DOI: [10.5281/zenodo.25178133](https://doi.org/10.5281/zenodo.25178133)
- [How much time do physical clocks hold, and what does it cost?](docs/paper/physical-clocks/) (v0.1). DOI: [10.5281/zenodo.25178139](https://doi.org/10.5281/zenodo.25178139)
- [How many instants does a pulsar tell apart?](docs/paper/pulsar-clock/) (v1.0). DOI: [10.5281/zenodo.25178148](https://doi.org/10.5281/zenodo.25178148)
- [Do living clocks forget days?](docs/paper/living-clocks/) (v1.0). DOI: [10.5281/zenodo.25178154](https://doi.org/10.5281/zenodo.25178154)
- [How much time does an ice sheet keep?](docs/paper/ice-time/) (v1.0). DOI: [10.5281/zenodo.25178162](https://doi.org/10.5281/zenodo.25178162)
- [Is the monsoon emergent, and when does a town become a city?](docs/paper/monsoon-city/) (v1.0). DOI: [10.5281/zenodo.25178166](https://doi.org/10.5281/zenodo.25178166)
- [Altermagnets as emergent clocks](docs/paper/altermagnet-clocks/) (v0.1). DOI: [10.5281/zenodo.25178177](https://doi.org/10.5281/zenodo.25178177)
- [Negative and null results from the N Prime study: a register of failed predictions, empty searches and unsupported hypotheses](https://nihalsulaiman.com/n-prime/negative-results/) (v1.1). DOI: [10.5281/zenodo.25178186](https://doi.org/10.5281/zenodo.25178186)

## Phase 1 results

The full tables are in [`docs/results/SUMMARY.md`](docs/results/SUMMARY.md) and the figures in [`docs/figures/`](docs/figures/). Headlines:

| Question | Result |
|---|---|
| Ground truth | π(10^k) for k = 1..12 all match OEIS A006880; π(10^12) = 37,607,912,018 in 5 min on a 4-core VM |
| H1: does every formula fail? | Yes. Polynomials emit composites (Euler at n = 40, purity 32% by n = 10^5); Mills is pure but covers 10^-251 of primes and needs the primes to build its constant; Willans is exact but exponential; JSWW gave 0 positive values in 200,000 random inputs; Rowland finds only 36 distinct primes in 10^7 steps |
| Counting at 10^12 | x/ln x off by −3.8%; Legendre +0.16%; li(x) +38,263; Riemann R(x) −1,476 |
| H2: Ulam diagonals | Bateman–Horn predicts prime counts on 1,005 diagonals with r = 0.99989 |
| H3: polar-plot rays | Fully explained by residues: residue model χ² p = 1.00, no-residue model p = 10^-273, 0 primes in empty rays |
| H4: gaps | Near-exponential (KS D falls 0.147 → 0.115 from 10^6 to 10^10); consecutive last digits repeat 17.9% of the time vs 25% if independent |
| H5: zeta zeros | 12,000 zero spacings fit GUE: ΔlogL(GUE−GOE) = 900, (GUE−Poisson) = 6,398; pair correlation matches Montgomery |
| Physics | The prime indicator diffracts: Bragg peaks at k = 1/2, 1/3, 1/6, 1/5, … |
| H6: machine learning | On held-out n ≈ 10^9 (coprime to 210), models on binary digits score AUC 0.50; residues mod 11–37 score 0.72. ML learns divisibility, nothing deeper |

## Phase 5: candidate equations (first draft)

Four candidates designed from the faults above, scored on the same harness. Labelled proven / exact / empirical / known; full write-up in [docs/research/CANDIDATES.md](docs/research/CANDIDATES.md).

| Candidate | Result | Honest status |
|---|---|---|
| N1: n² + n + A with A maximising the Bateman–Horn constant | A = 247,757: +24.2% primes vs Euler for n < 10⁷, but composite at n = 0 | known polynomial (rediscovered) |
| N2: explicit formula, 1,000 zeros, sharp vs damped | error +34 at 10¹² vs −1,476 for R(x); damping rejected | Riemann's formula, measured |
| N3: nearest prime to π_N⁻¹(n) | exact 41% of the time vs 0.3% for Cipolla (n ≤ 6.6×10⁵) | known approach, measured |
| N4: gap-coded constant, p_{n+1} = p_n + 2⌊M_n x_n⌋ | 2.4–2.8× fewer digits than Fridman et al. (2019) for 10⁶ primes; still circular | N4u proven for all n; not found in the literature we searched |

## N Prime Bench (NPB-1)

A benchmark for finding better prime equations: four tasks with fixed training ranges and much larger held-out test ranges, leakage guards (fresh test draws, a formula grammar capped at about 400 bits), and baselines from the classics, N1–N4 and machine learning. Pure ML fails to extrapolate (gradient boosting and neural nets miss by 10³–10⁵ RH units at 10⁹–10¹²); the zeta zeros (N2, N3) lead tasks C and N. A theory-guided search found **N5 = n² + n + 231,112,550,010,887**, 19% more primes than N1 on held-out n. Details in [docs/research/BENCH.md](docs/research/BENCH.md).

## Phase 7: primes from nature, and primes at work

Every natural system modelled (cicada broods, drifting biological clocks, wave interference, crystal Bragg peaks, quantum-chaos spectra) reduces to a sieve or to the Riemann zeros, each with a measured fault line (e.g. a resonance detector needs T* ≈ 4.9·x). A GUE spectrum with the zeros' statistics recovers nothing. Candidate **N6** (Bragg-spectral detector) is exact below 3,061 with 5,000 zeros. Where primes do real work: LPS Ramanujan networks (as good as random, but certified, and girth 8–9 vs 3 for codes), quadratic-residue diffusers, MURA telescope masks, Costas radar arrays and Zadoff–Chu 4G/5G signals (composite sizes fail). N6 adopted. Also flagged: a sharp, predictable emergence threshold in deep sparse networks. Details in [docs/research/NATURE.md](docs/research/NATURE.md).

**Phase 7D: N6 in practical systems** (`nprime practical`, 7 Dec 2026). N6 classifies every prime size fixed in current standards correctly (PRACH 139/571/839/1151, diffusers, MURA, Costas, LPS) from 1,000 zeros on, picks the right uplink Zadoff–Chu length for 96% of 3–275 RB with 5,000 zeros, and fails safe (misses, not false primes), but costs ~100× a Miller–Rabin test. Used directly as a design, neither half beats the standard: prime pulse positions are worse than random, primes are not the best CRT moduli, and zeta-zero chirp banks lose to uniform spacing. Details in [docs/research/PRACTICAL.md](docs/research/PRACTICAL.md).

## 3D lab and manifold tests

[`web/lab3d/`](web/lab3d/) is a browser 3D lab (three.js) with nine zoomable scenes: residue helix, Ulam cube, Sacks spiral split into Ω(n) sheets, residue torus, Gaussian and Eisenstein primes, quaternion primes, the zeta landscape, prime-gap phase space and Chebyshev races. Live at [nihalsulaiman.com/n-prime/3d/](https://nihalsulaiman.com/n-prime/3d/).

`nprime manifolds` tests whether prime gaps lie on a low-dimensional manifold (correlation dimension, nonlinear prediction, persistent homology, TwoNN, residue torus). Verdict on 964,787 primes near 10⁹: no low-dimensional manifold; the only folds are arithmetic (the residue torus and the mod-3 rule on consecutive gaps). See [docs/research/MANIFOLDS.md](docs/research/MANIFOLDS.md).

## Phase 2a results (statistics pass over every prime to 10^12)

`nprime atlas2 --out atlas/` reproduces these; one parallel pass over all 37.6 billion primes below 10^12 takes 9.4 minutes on 4 cores. Figures 13–18 are in [`docs/figures/`](docs/figures/), raw numbers in `docs/results/P2_*.json`.

| Question | Result |
|---|---|
| Twin primes | 1,870,585,220 twin pairs below 10^12; matches OEIS A007508 at every power of ten 10^7..10^12. Hardy–Littlewood 2C₂∫dt/ln²t is off by only −0.0014% at 10^12 |
| Maximal gaps | All 50 record gaps to 10^12 found and matched to OEIS A005250/A002386 (largest: 540 after 738,832,927,927). Cramér ratio g/ln²p peaks at 0.795 (gap 456 at 25,056,082,087), below 1 as Cramér predicts |
| Chebyshev's bias | 3 mod 4 leads 1 mod 4 by 63,337 at 10^12; the lead first flips at 26,861; 13,306 lead changes counted prime by prime. 2 mod 3 leads 1 mod 3 by 44,976 |
| Goldbach | Every even number 4..2·10^6 is a sum of two primes; observed/Hardy–Littlewood = 0.965 ± 0.011 |
| H4, revisited | Window 10^9..1.02·10^9: KS distance of prime gaps vs Granville's model 0.0046, vs Cramér 0.092, vs exponential 0.124. Gaps divisible by 6: primes 44.7%, Granville 44.8%, Cramér 14.7%. Granville's sieved random model wins |
| H3, calibrated | Bernoulli permutation null (500 draws): χ² 1,987 vs 2,046 ± 35, two-sided p = 0.088. Polar rays are fully explained by residues; no extra order |

## Phase 2b results (past 10^12)

`nprime atlas3 --upto 1e13 --work DIR` runs three exact methods, each checked against published values: a full sieve pass over all 346 billion primes below 10^13 (2 h 14 min on 4 cores), exact π(x) by Lucy's recursion (Meissel–Lehmer family, no sieve) to 10^16, and exact window sieves of width 10^10 at 10^9 … 10^18. Expensive passes are cached in `DIR` (never in the repo). Figures 19–24 in [`docs/figures/`](docs/figures/), numbers in [`docs/results/P2b_SUMMARY.md`](docs/results/P2b_SUMMARY.md).

| Question | Result |
|---|---|
| π(x) | π(10^13) = 346,065,536,839 by sieve and by Lucy; π(10^14), π(10^15), π(10^16) = 279,238,341,033,925 by Lucy. All equal OEIS A006880 |
| Twin primes | 15,834,664,872 pairs below 10^13 (A007508 ✓). In windows up to 10^18, twins ÷ Hardy–Littlewood = 1 ± 0.0005 |
| Record gaps | 55 below 10^13, identical to the published list (largest 674 after 7,177,162,611,713). Window maxima at 10^14–10^18 fall to g/ln²p ≈ 0.43–0.53 |
| Mod-4 race | 194,367 terms of A007350 (leader changes, ties keep the leader) and 418,933 primes where the race is −1 (A051025): both exact. All 8 known zones below 10^13 found, the 8th from 9,103,362,505,801 to 9,543,313,015,309 |
| Last-digit bias | Consecutive primes share a last digit 18.27% of the time at 10^9 and 21.14% at 10^18 (25% if independent). The first-order Lemke Oliver–Soundararajan term overshoots by ~0.5–1.2 points; one fitted second-order term c₂ = −0.92 fits all ten heights |
| Correction | Phase 2a's "13,306 lead changes" to 10^12 counted crossings of the 0/−1 boundary. Under the standard definition (A007350) there are 5,948 leader changes below 10^12 |

## Data policy

Prime datasets are regenerated locally and never committed. See [docs/DATA.md](docs/DATA.md) and, for the smallest hosting formats, [docs/STORAGE.md](docs/STORAGE.md).

## Cite

See [CITATION.cff](CITATION.cff). Sulaiman, N. (2026). *N Prime: A Visual Atlas of the Primes*. https://nihalsulaiman.com

## Seeing primes (phase 2b)

`nprime creative --out creative/` draws 16 figures and 5 animations that look at the primes in new ways: an Ulam landscape from four camera angles, a residue cylinder, the wheel of 210, a Hilbert curve, a sunflower spiral, a 360° dial, the prime race over time, last-digit pairs, prime minutes and prime days, cicada cycles, gap distributions against random waiting times, zeta-zero spacings against random-matrix energy levels, the Fourier spectrum of the primes, and six theorems where π, e and γ come out of the primes, next to digit coincidences. `creative/facts.json` holds every number quoted in the explanations. Explained for a general audience at [nihalsulaiman.com/n-prime/seeing/](https://nihalsulaiman.com/n-prime/seeing/). Needs the first 2,000 zeta zeros (computed and cached to `data/` on first run, about 10 minutes).
