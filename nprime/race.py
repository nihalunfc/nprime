"""Exact mod-4 prime race bookkeeping from a statistics pass.

Uses the per-segment rows of ``stats_pass.run`` (race minimum/maximum/end per
segment) to find every segment where the race between primes 3 mod 4 and
1 mod 4 can reach -1 or below, re-sieves only those, and stitches the result.
It reproduces two published sequences, so it checks the whole pass:

* OEIS A007350, primes where the leader changes (ties keep the old leader);
* OEIS A051025, primes p with pi(p;4,3) - pi(p;4,1) = -1.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .sieve import simple_sieve, _mark_segment


@njit(cache=True)
def _scan(buf, lo, n, start, out, flips, kf):
    race = start
    first_nz = 0
    last_nz = 0
    nflip = 0
    nm1 = 0
    nneg = 0
    fm1 = 0
    lm1 = 0
    for i in range(n):
        if buf[i]:
            p = lo + 2 * i + 1
            race += -1 if p % 4 == 1 else 1
            if race == -1:
                nm1 += 1
                if fm1 == 0:
                    fm1 = p
                lm1 = p
            if race < 0:
                nneg += 1
            if race != 0:
                sg = 1 if race > 0 else -1
                if first_nz == 0:
                    first_nz = sg * p          # signed prime: first nonzero after start
                elif (last_nz > 0) != (sg > 0):
                    nflip += 1
                    if kf < flips.shape[0]:
                        flips[kf] = sg * p
                    kf += 1
                last_nz = sg
    out[0] = nm1; out[1] = nneg; out[2] = first_nz; out[3] = last_nz; out[4] = nflip
    out[5] = fm1; out[6] = lm1
    return kf


@njit(parallel=True, cache=True)
def _scan_many(sel, starts, seg, base, outs, flips):
    for j in prange(sel.shape[0]):
        buf = np.empty(seg // 2, dtype=np.uint8)
        lo = sel[j] * seg
        _mark_segment(buf, lo, lo + seg, base)
        _scan(buf, lo, seg // 2, starts[j], outs[j], flips[j], 0)


def mod4_race(per_segment: np.ndarray, seg: int, upto_index: int | None = None) -> dict:
    """per_segment columns 14,15,16 = race min, max, end (race = #3 mod 4 - #1 mod 4)."""
    rows = per_segment if upto_index is None else per_segment[:upto_index]
    rend = rows[:, 16]
    start = np.concatenate([[0], np.cumsum(rend)[:-1]]).astype(np.int64)
    # odd primes only in segments; prime 3 makes the race +1 at x=3, so start
    # counts are relative to "after 2": the segment kernel already includes 3.
    sel = np.nonzero(start + rows[:, 14] <= 0)[0].astype(np.int64)
    nseg = rows.shape[0]
    base = simple_sieve(math.isqrt(nseg * seg) + 1)
    outs = np.zeros((sel.size, 7), np.int64)
    flips = np.zeros((sel.size, 64), np.int64)
    _scan_many(sel, start[sel], seg, base, outs, flips)
    # stitch leader changes across segments (leader is + from p = 3 on)
    leader = 1
    terms = [3]
    n_terms = 1
    for j in range(sel.size):
        nm1, nneg, fnz, lnz, nflip = outs[j, :5]
        if fnz == 0:
            continue
        if (1 if fnz > 0 else -1) != leader:
            n_terms += 1
            if len(terms) < 200:
                terms.append(abs(int(fnz)))
        n_terms += int(nflip)
        for v in flips[j, :min(int(nflip), 64)]:
            if len(terms) < 200:
                terms.append(abs(int(v)))
        leader = int(lnz)
    # zones: clusters of segments holding a prime with race = -1, split where the
    # x-distance between hits exceeds 10% of x
    zones = []
    for j in np.nonzero(outs[:, 0])[0]:
        f, l, c = int(outs[j, 5]), int(outs[j, 6]), int(outs[j, 0])
        if zones and f - zones[-1]["last"] < 0.1 * f:
            zones[-1]["last"] = l; zones[-1]["terms"] += c
        else:
            zones.append(dict(first=f, last=l, terms=c))
    return dict(segments_rescanned=int(sel.size), leader_change_terms=n_terms,
                leader_change_first_terms=terms, primes_with_race_minus1=int(outs[:, 0].sum()),
                primes_where_1mod4_leads=int(outs[:, 1].sum()), final_race=int(rend.sum()),
                zones=zones)
