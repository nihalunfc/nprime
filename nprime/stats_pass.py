"""One parallel pass over all primes up to N collecting distribution statistics.

Per segment (in parallel): prime count, twin pairs inside, the largest gap
inside (and where), counts by residue mod 4, mod 3 and last digit, the first
and last prime, and the prefix extrema of the mod-4 race. A sequential merge
then stitches segment boundaries (gaps and twins across them), finds every
record (maximal) gap, and locates Chebyshev-race sign changes exactly by
re-sieving only the few segments where a change can occur.

This is what lets twin-prime counts, maximal gaps and prime races be checked
to 10^12 on a laptop.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange

from .sieve import simple_sieve, _mark_segment

SEG = 2_000_000  # integers per segment; divides 10^k for k >= 7 so checkpoints are exact


@njit(cache=True)
def _seg_stats(buf, lo, n):
    # returns: count, first, last, twins, maxgap, maxgap_at, r4_1, r4_3, r3_1, r3_2,
    #          d1, d3, d7, d9, race_min, race_max, race_end  (race: #(3 mod 4) - #(1 mod 4))
    cnt = 0
    first = 0
    last = 0
    twins = 0
    maxgap = 0
    maxat = 0
    r41 = 0; r43 = 0; r31 = 0; r32 = 0
    d1 = 0; d3 = 0; d7 = 0; d9 = 0
    race = 0; rmin = 0; rmax = 0
    for i in range(n):
        if buf[i]:
            p = lo + 2 * i + 1
            if cnt == 0:
                first = p
            else:
                g = p - last
                if g == 2:
                    twins += 1
                if g > maxgap:
                    maxgap = g
                    maxat = last
            last = p
            cnt += 1
            if p % 4 == 1:
                r41 += 1
                race -= 1
            else:
                r43 += 1
                race += 1
            if race < rmin:
                rmin = race
            if race > rmax:
                rmax = race
            m3 = p % 3
            if m3 == 1:
                r31 += 1
            elif m3 == 2:
                r32 += 1
            d = p % 10
            if d == 1:
                d1 += 1
            elif d == 3:
                d3 += 1
            elif d == 7:
                d7 += 1
            elif d == 9:
                d9 += 1
    return cnt, first, last, twins, maxgap, maxat, r41, r43, r31, r32, d1, d3, d7, d9, rmin, rmax, race


@njit(parallel=True, cache=True)
def _all_segments(nseg, seg, base, out):
    for s in prange(nseg):
        buf = np.empty(seg // 2, dtype=np.uint8)
        lo = s * seg
        _mark_segment(buf, lo, lo + seg, base)
        r = _seg_stats(buf, lo, seg // 2)
        for k in range(17):
            out[s, k] = r[k]


@njit(cache=True)
def _race_crossings(buf, lo, n, start, out, k):
    # record x where race (#3mod4 - #1mod4) changes sign (enters <= 0 territory from > 0 etc.)
    race = start
    for i in range(n):
        if buf[i]:
            p = lo + 2 * i + 1
            prev = race
            race += -1 if p % 4 == 1 else 1
            if (prev < 0) != (race < 0):
                if k < out.shape[0]:
                    out[k] = p if race < 0 else -p
                k += 1
    return k


def run(N: int, seg: int = SEG, log=print) -> dict:
    t0 = time.time()
    N = int(N)
    nseg = N // seg
    base = simple_sieve(math.isqrt(N) + 1)
    out = np.zeros((nseg, 17), np.int64)
    _all_segments(nseg, seg, base, out)
    t1 = time.time()
    hi = nseg * seg
    # sequential merge (prime 2 handled separately; segments hold odd primes)
    total = 1 + int(out[:, 0].sum())
    twins = int(out[:, 3].sum())
    records = [(1, 2)]
    best = 1
    prev_last = 2
    race = 0
    race_segments = []
    # checkpoints at powers of ten (segment-aligned values approximate x; exact counts at segment ends)
    checkpoints = []
    nextk = 2
    cum = {"pi": 1, "twins": 0, "r41": 0, "r43": 0, "r31": 0, "r32": 0}
    for s in range(nseg):
        cnt, first, last, tw, mg, mat = out[s, :6]
        if cnt:
            g = first - prev_last
            if g == 2:
                twins += 1
                cum["twins"] += 1
            if g > best:
                best = g
                records.append((int(g), int(prev_last)))
            if mg > best:
                # inside-segment maximum; earlier records inside the same segment
                # can be missed, so re-scan this segment exactly
                records.extend(_records_in_segment(s * seg, seg, base, best))
                best = records[-1][0]
            prev_last = last
        # race
        rmin, rmax, rend = out[s, 14:17]
        if (race >= 0 and race + rmin < 0) or (race < 0 and race + rmax >= 0):
            race_segments.append((s, race))
        race += int(rend)
        cum["pi"] += int(cnt); cum["twins"] += int(tw)
        for key, col in (("r41", 6), ("r43", 7), ("r31", 8), ("r32", 9)):
            cum[key] += int(out[s, col])
        end = (s + 1) * seg
        while nextk <= 15 and 10**nextk <= end and 10**nextk > end - seg:
            checkpoints.append(dict(x_segment_end=end, k=nextk, **cum))
            nextk += 1
    # exact race sign changes
    crossings = []
    buf = np.empty(seg // 2, dtype=np.uint8)
    for s, start in race_segments:
        lo = s * seg
        _mark_segment(buf, lo, lo + seg, base)
        o = np.zeros(10000, np.int64)
        k = _race_crossings(buf, lo, seg // 2, start, o, 0)
        crossings.extend(int(v) for v in o[:min(k, 10000)])
    digits = out[:, 10:14].sum(axis=0) + np.array([0, 1, 0, 0])  # add prime 3; 2 and 5 excluded
    res = dict(N=hi, pi=total, twin_pairs=twins, maximal_gaps=records,
               residues_mod4={"1": int(out[:, 6].sum()), "3": int(out[:, 7].sum())},
               residues_mod3={"1": int(out[:, 8].sum()), "2": int(out[:, 9].sum()) + 0},
               last_digits={"1": int(digits[0]), "3": int(digits[1]), "7": int(digits[2]), "9": int(digits[3])},
               race_mod4_final=race, race_mod4_sign_changes=crossings[:200],
               race_mod4_n_sign_changes=len(crossings), seconds_parallel=t1 - t0,
               seconds_total=time.time() - t0, segment=seg)
    res["per_segment"] = out  # for figures (not serialised)
    return res


def _records_in_segment(lo, seg, base, best):
    buf = np.empty(seg // 2, dtype=np.uint8)
    _mark_segment(buf, lo, lo + seg, base)
    idx = np.nonzero(buf)[0]
    p = lo + 2 * idx + 1
    p = p[p > 2]
    g = np.diff(p)
    recs = []
    for i in range(g.size):
        if g[i] > best:
            best = int(g[i])
            recs.append((best, int(p[i])))
    return recs
