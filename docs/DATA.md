# Data policy

Prime datasets are **never committed** to this repository. They are cheaper
to regenerate than to download, and keeping them out keeps the repo small.

| Tier | Range | Primes | Gap-byte store | Rebuild |
|---|---|---:|---:|---|
| Bundled | ≤ 10^7 | 664,579 | 0.7 MB | generated on the fly |
| Standard | ≤ 10^9 | 50,847,534 | ~49 MB | `nprime store build store/ --upto 1e9` (~2 s) |
| Research | ≤ 10^10 | 455,052,511 | ~455 MB | `--upto 1e10` (~25 s) |
| Billions | ≤ 10^11 | 4,118,054,813 | ~4.1 GB | `--upto 1e11` |
| On demand | any window < 2^63 | – | none | `nprime.sieve.primes_between(a, b)` |

Format `NPRIME01`: one file per 10^8 range; header (magic, lo, hi, first prime,
count) then one byte per prime holding (p[i+1] − p[i]) / 2. `manifest.json`
stores a SHA-256 per chunk and π at each chunk boundary, so a regenerated
store can be checked bit-for-bit (`nprime store verify store/`).

Zeta zeros are computed with `mpmath.zetazero` and cached in `data/` (ignored).
