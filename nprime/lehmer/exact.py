"""Independent exact check of the cyclic-set bound (integer arithmetic only).

Second implementation of nprime.lehmer.three for the cases where the bound
is reached at small primes: plain Python, sympy prime lists, and exact
rational products (no floating point).  For every cyclic T it finds the
least N with  base * prod_T q/(q-1) * prod(first N T-eligible primes) > k_min.
"""
from __future__ import annotations

from sympy import primerange

from .three import cyclic_subsets


def exact_bound(small, with3: bool, k_min: int, y_max: int):
    from fractions import Fraction
    Ts = sorted(cyclic_subsets(small), key=lambda T: -float(
        __import__('math').prod(Fraction(q, q - 1) for i, q in enumerate(small) if int(T) >> i & 1)))
    pool = [p for p in primerange(max(small) + 1, y_max)
            if p % 3 != 0 and (not with3 or p % 3 == 2)]
    best = None
    for T in Ts:
        qs = [small[i] for i in range(len(small)) if int(T) >> i & 1]
        num, den = (3, 2) if with3 else (1, 1)
        for q in qs:
            num *= q
            den *= q - 1
        c = 0
        crossed = num > k_min * den
        lim = None if best is None else best[0]
        if not crossed:
            for p in pool:
                if lim is not None and (1 if with3 else 0) + len(qs) + c >= lim:
                    break  # cannot beat the current minimum
                if any(p % q == 1 for q in qs):
                    continue
                num *= p
                den *= p - 1
                c += 1
                if num > k_min * den:
                    crossed = True
                    break
        if not crossed and (lim is None or (1 if with3 else 0) + len(qs) + c < lim):
            raise RuntimeError(f"T={qs} not crossed below {y_max}")
        K = (1 if with3 else 0) + len(qs) + c
        if best is None or K < best[0]:
            best = (K, qs)
    return {"omega_lower_bound": best[0], "best_T": best[1], "n_subsets": len(Ts)}
