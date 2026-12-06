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

**Level of detail.** When the camera stops, each scene recomputes only the region in view: exact primes
when they fit the point budget, density cells otherwise. The zeta grid is re-sampled at the same
resolution over the smaller window, so zooming in resolves detail instead of enlarging pixels.

**Correctness.** `node test.mjs` checks the sieve and Miller–Rabin against known prime counts, the
Ulam-cube numbering is a bijection, Gaussian and Eisenstein prime counts against the splitting laws, and
ζ(s) (Euler–Maclaurin) against mpmath values and the first ten zeros to 10⁻⁹.

```bash
npm install
npm test
node build.mjs ../../../nihalunfc.github.io/public/n-prime/3d   # site build
```

MIT licence. Images you export carry a light "N Prime · nihalsulaiman.com" mark; CC BY 4.0.
