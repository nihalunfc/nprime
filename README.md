# N Prime: A Visual Atlas of the Primes

**Nihal Sulaiman** · research project · [nihalsulaiman.com/n-prime](https://nihalsulaiman.com/n-prime/) · code MIT, figures CC BY 4.0

N Prime is a visual fault analysis of prime-number formulas. Every major prime formula or method is run on the same verified data and drawn in the same visual grammar, so the picture shows **where and why each one fails**. The project uses mathematics (number theory, analytic estimates), physics (diffraction, random-matrix theory), data analysis (hypothesis tests on billions of primes) and machine learning. Its final phase designs new equations from the faults it finds.

This repository is the open tool behind the study. Anyone can run it locally to regenerate every figure in the paper, and to export their own images, GIFs, videos and wallpapers.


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
| `nprime.export` | PNG, GIF, MP4, WebM, wallpaper presets, watermark and metadata |

## Phase 1 results

The full tables are in [`docs/results/SUMMARY.md`](docs/results/SUMMARY.md) and the figures in [`docs/figures/`](docs/figures/). Headlines:

_Results land with the first full atlas build (next pull request)._

## Data policy

Prime datasets are regenerated locally and never committed. See [docs/DATA.md](docs/DATA.md).

## Cite

See [CITATION.cff](CITATION.cff). Sulaiman, N. (2026). *N Prime: A Visual Atlas of the Primes*. https://nihalsulaiman.com
