# N Prime 3D lab

Interactive 3D views of the primes, live at [nihalsulaiman.com/n-prime/3d/](https://nihalsulaiman.com/n-prime/3d/).
Everything is computed in the browser; there is no data file.

| Scene | What it shows |
|---|---|
| `helix` | integers on a helix of turn length m; primes on the φ(m) coprime lines |
| `ulam-cube` | Ulam spiral in cubic shells; exact primes or density vs 1/ln n |
| `sacks` | Sacks spiral with every integer lifted to Ω(n): one sheet per number of prime factors |
| `torus` | residue torus ℤ/a × ℤ/b (CRT); counts per class and Chebyshev bias |
| `gaussian` | Gaussian and Eisenstein primes on two sheets of the norm paraboloid, any window |
| `quaternion` | Lipschitz and Hurwitz quaternion primes: 3D slices, or one norm shell projected from S³ |
| `zeta` | log abs(zeta) over the critical strip, coloured by phase, with Re = 0 and Im = 0 curves and the zeros |
| `gaps` | Takens delay embedding of consecutive prime gaps |
| `race` | three Chebyshev races (mod 4, 3, 5) as one 3D path |

**Seeing primes, interactive** (`src/seeing.js`): live versions of the pictures on
[nihalsulaiman.com/n-prime/seeing/](https://nihalsulaiman.com/n-prime/seeing/), made by `nprime creative`.

| Scene | Static picture | What you can change |
|---|---|---|
| `landscape` | prime landscape (Ulam terrain) | spiral size up to ~10^7.4, diagonal window, smoothing, height, colours; zoom in for one value per number and the primes themselves |
| `wheel` | wheel of 210 | row length m (6 … 2310), numbers up to 10^8, colour by column or twin primes |
| `hilbert` | Hilbert curve | grid 2^3 … 2^12; zoomed out, aligned blocks are exact counts (one run of 4^k numbers each); zoomed in, the curve itself |
| `sunflower` | sunflower spiral | turn per seed (golden angle, Fibonacci fractions or any angle), N up to 10^7, shaded arms |
| `dial` | 360° dial | steps per turn m, N up to 10^7, colour by gap / spoke, lift primes by their gap into 3D |
| `digits` | last-digit pairs | base, start up to 10^12, window, k-th next prime, 3D bars against the fair-dice plane |
| `gapshape` | gap ridgeline | sizes 10^3 … 10^14, window, log scale; ribbons resampled over the zoomed range |
| `spectrum` | sound of the primes | N = 2^12 … 2^22, labelled rhythms a/q with the (μ(q)/φ(q))² prediction, odd numbers only; zoom in to single frequency bins |

The residue cylinder is the `helix` scene with `m = 30` and "one colour per line"; the prime race film is the `race` scene.
Every scene has camera azimuth and elevation sliders, and **Copy link** stores the settings and the camera in the address.

**Level of detail.** When the camera stops, each scene recomputes only the region in view: exact primes
when they fit the point budget, density cells otherwise. The zeta grid is re-sampled at the same
resolution over the smaller window, so zooming in resolves detail instead of enlarging pixels.

**Correctness.** `node test.mjs` checks the sieve and Miller–Rabin against known prime counts, the
Ulam-cube numbering is a bijection, Gaussian and Eisenstein prime counts against the splitting laws, and
ζ(s) (Euler–Maclaurin) against mpmath values and the first ten zeros to 10⁻⁹, and the layouts used by the
Seeing-primes scenes (Ulam numbering, Hilbert curve both ways and its block property, FFT, φ and μ).

```bash
npm install
npm test
node build.mjs ../../../nihalunfc.github.io/public/n-prime/3d   # site build
```

MIT licence. Images you export carry a light "N Prime · nihalsulaiman.com" mark; CC BY 4.0.
