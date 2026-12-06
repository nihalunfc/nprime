# Compact storage formats (if we ever host data)

Hosting is optional: the sieve regenerates any range faster than most
connections can download it. If a dataset is published, these are the
measured sizes (Dec 2026, this repo's code):

## Primes ≤ 10^9 (50,847,534 primes)

| Format | Size | Bits / prime | Notes |
|---|---:|---:|---|
| CSV text | ~500 MB | ~80 | human-readable, largest |
| uint64 array | 407 MB | 64 | |
| uint32 array | 203 MB | 32 | only below 2^32 |
| **NPRIME01 half-gap bytes** | 51 MB | 8 | one byte (p[i+1]−p[i])/2 per prime; random access per 10^8 chunk |
| mod-30 wheel bitmap | 33 MB | 5.2 | 8 bits per 30 integers; O(1) "is n prime?" |
| **half-gap bytes + xz** | **28.5 MB** | **4.5** | smallest; stream-decode only |

The gap distribution's entropy (≈ 4.4 bits at 10^9) is the floor for any
lossless prime list; xz on half-gap bytes is within ~2% of it. The bitmap
beats raw gap bytes below about e^30 ≈ 10^13, because density 1/ln x is
above 1/30 there; above that the gap stream wins.

## Zeta zeros (first 12,000 imaginary parts)

| Format | Size |
|---|---:|
| CSV, 9 decimals | 181 KB |
| float64 | 96 KB |
| delta-varint of round(γ·10^9) | 60 KB |
| **delta-varint + xz** | **52 KB** |

Store differences γ(n+1) − γ(n) (mean spacing ≈ 2π / ln(γ/2π)) as
integers in units of 10^-9 with LEB128 varints, then xz. Published zeros
(Odlyzko, LMFDB) should be credited rather than re-hosted.
