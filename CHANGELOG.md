# Changelog

## Unreleased
- Verification, final six papers (8 Dec 2026): independent two-pass review, record docs/reviews/2026-12-08-final-six.md with checks in docs/reviews/final-six-checks/. New versions: origin of time v2.1, abc v1.2, prime gaps v2.1, cosmology v2.1, Legendre v1.2, Lehmer v1.2. Code: `legendre.m2_tail_max` uses each n's own log and a full w grid; `cosmo_opt` entropy ledger uses Egan–Lineweaver Table 1 throughout; `abc` searches c < X explicitly; paper generators carry the same fixes.
- Study G2, does gravity pass the emergence test: `nprime emergent-gravity` (random tensor networks: exact annealed Renyi-2 -> Ising check, transfer-matrix area law = Onsager tension tau(D) = ln[D(D-1)/(D+1)], threshold D_c = 1+sqrt2, one-nat onset W* ~ 2/tau, quenched check; SYK large-N Schwinger-Dyson s0 = 0.2324, c = 0.395 and exact diagonalisation to N = 22; causal-set dimension and manifold twin tests; one-loop Standard Model forgetting test for dimensionless couplings). New section `gravity.tex` of the G1 paper (version set when the hierarchy section lands); results docs/results/G2_emergent_gravity.json.
- Study Q1, optimal clock: are the primes the optimal clock? `nprime optclock` (primes against Cramér, Granville, Hawkins, lucky, ludic, Beurling and admissible sets to 1e8; time-order frontier with the square-root law c = sqrt(2(pi^2/3 - 3)); Hardy-Littlewood law and prime windows to 1e30). New section of the Q1 paper, draft v1.3.
- Study QU, entropy below the uncertainty border: `nprime uncertainty` (entropic uncertainty with and without quantum memory, the time count bought by a quantum memory ln N_T = H(E|B) - S(A|B), N-qubit clocks sqrt(N) vs N+1, no-signalling and the Lieb-Robinson cone for shared time, equilibration hiding time). Section `uncertainty.tex` and figure 6 of the flagship paper via `nprime uncertainty-paper`; results docs/results/QU_quantum_uncertainty.json.
- Study C2, the universe as an entropy optimisation: `nprime cosmo-opt` (Friedmann flow as a replicator / Fisher-Rao gradient flow, Price-equation test of q(z) on the C1 posteriors, horizon-entropy inflection, Fisher-Rao path length, functional PCA and diffusion maps of fitted histories, entropy ledger, causal-entropic weighting of Lambda). Write-up docs/research/ENTROPY_OPTIMISATION.md, results docs/results/C2_entropy_optimisation.json, figures docs/figures/cosmo_opt/, paper draft docs/paper/entropy-optimisation/.
- Study GB1 v1.2, the Goldbach factor of two: it is the Hardy–Littlewood local factor of the prime 2 (q = 2n − p is odd, prime with probability 2/ln q). `goldbach_theory.predicted_fano(parity=True)` (default) and an independent derivation `predicted_fano_sieved`; out-of-sample partial-count windows at 1e10, 1e12, 1e14 (`goldbach_scripts/parity_run.py`), figure gb08, paper v1.2.
- Study ABC1, the abc conjecture by three routes: `nprime abc` (exhaustive hits to 10^9 matching OEIS A216370, three pre-registered local models vs counts to 10^18, growth-law hold-out, Hall/Pillai route). Write-up docs/research/ABC.md, paper draft docs/paper/abc/.
- `nprime shapes --part hu`: hat-tiling hyperuniformity on patches up to 2.55 million tiles with bootstrap error bars (figures t09-t10, `docs/results/shapes/shapes_hu.json`); shapes paper v1.1.
- Clay track, four problems with data: `nprime clay [--part bsd|sat|ym|hodge]` (BSD on Cremona's tables with own point counts, random 3-SAT and factoring-as-SAT, SU(2)/U(1) lattice gauge, Fermat Hodge counts). Write-ups docs/research/CLAY_*.md, figures docs/figures/clay_*/, results docs/results/clay_*.json, paper draft docs/paper/clay/.
- Study P8, Pillai's conjecture with data: `nprime pillai` (pre-registered tests, census, counting law, gap growth, occupancy with hold-outs), paper draft in `docs/paper/pillai/`.
- Study P8 v1.1: hold-out window at c ~ 1e10 (`occupancy_window`), residual figure p05, paper v1.1.
- `nprime shapes` (phase 7E): physical meaning of unusual shapes. Hat monotile generator with checks (`nprime/hatgen.py`), diffraction / hyperuniformity / electron spectra of hat and Penrose tilings, E8 masses in the Ising chain and E8 as a quantizer, Leech minimal vectors, 600-cell and 24-cell ground states, Lennard-Jones icosahedral order, random-polygon knotting, exotic-sphere counts and their primes. Write-up `docs/research/SHAPES.md`, figures `docs/figures/shapes/`.
- `nprime kaprekar`: phase 7 study of Kaprekar's routine (every base and digit length, reduced difference-vector engine), self numbers and Kaprekar numbers; 11 pre-registered checks. Paper draft in docs/paper/kaprekar/.
- Study C, Collatz as an emergent system: `nprime collatz` (`nprime/collatz.py`, `collatz_figs.py`), write-up docs/research/COLLATZ.md, pre-registration docs/research/COLLATZ_PREREG.md, results docs/results/collatz/, figures docs/figures/collatz/.
- Study H1 (Clay track): `nprime hodge`, Hodge classes on Fermat varieties, K3 and CM abelian varieties; paper draft in docs/paper/hodge.

## 1.0.0 (7 December 2026): Prime Atlas
- New scenes: `twins` (twin primes on the Ulam spiral) and `gaussian` (Gaussian primes).
- New animations: `sacks-grow` and `ulam-grow`; `explicit` now holds each step for one second.
- `nprime list` shows every scene, animation, preset, theme and overlay.
- `nprime pack` renders the release pack: stills, wallpapers, GIFs and MP4s.
- Wallpaper presets accept any `WxH`; Ulam, twin and Gaussian scenes fill the whole frame; the Sacks spiral fits portrait screens.
- Releases are published by `.github/workflows/release.yml` with the render pack attached.

## 0.1.0 (6 December 2026)
- First public version: sieve, prime store, formula harness, layouts, renderer, export with watermark, phase 1 atlas.
