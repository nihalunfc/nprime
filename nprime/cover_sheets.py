"""Roadmap E6: do primes prefer a sheet of the covering map w = z^(1/k) of the polar layout?

Sheet b(n) = floor(n / 2pi) mod k. For k = 3 the prime counts are uneven (chi-square p ~ 0.005 at 1e7).
The cause is a residue class: 2130/113 is within 1.6e-6 of 6pi (from 710/113 ~ 2pi), so up to ~1e8 the
sheet of n is fixed by n mod 2130 = 2*3*5*71. Integers coprime to 2130 reproduce the imbalance.
    python -m nprime.cover_sheets [X]   -> docs/results/E6_cover_sheets.json
"""
import json, math, sys
import numpy as np
from scipy.stats import chisquare


def primes_to(X):
    s = np.ones(X + 1, dtype=bool); s[:2] = False
    for p in range(2, int(X ** 0.5) + 1):
        if s[p]: s[p * p::p] = False
    return np.nonzero(s)[0]


def sheet_shares(v, k):
    c = np.bincount((np.floor(v / (2 * math.pi)).astype(np.int64)) % k, minlength=k)
    return c, c / c.sum() * k


def run(X=10 ** 7, ks=(2, 3, 4, 5, 6, 7)):
    P = primes_to(X).astype(np.float64)
    n = np.arange(1, X, dtype=np.int64)
    co = n[np.gcd(n, 2130) == 1].astype(np.float64)
    out = {'X': X, 'sheets': []}
    for k in ks:
        c, sh = sheet_shares(P, k)
        _, mod = sheet_shares(co, k)
        out['sheets'].append({'k': k, 'counts': c.tolist(), 'shares': sh.round(5).tolist(),
                              'p_uniform': float(chisquare(c).pvalue), 'coprime_2130_shares': mod.round(5).tolist()})
    out['note'] = '6*pi - 2130/113 = %.3g' % (6 * math.pi - 2130 / 113)
    return out


if __name__ == '__main__':
    X = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10 ** 7
    r = run(X)
    json.dump(r, open('docs/results/E6_cover_sheets.json', 'w'), indent=1)
    for s in r['sheets']: print(s['k'], s['shares'], '%.3g' % s['p_uniform'], s['coprime_2130_shares'])
