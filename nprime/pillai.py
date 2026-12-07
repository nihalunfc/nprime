"""Study P8: Pillai's conjecture with data.

Every pair of distinct perfect powers is a^p versus b^q with p, q prime.  For each pair of
primes p < q we walk the q-th powers a^q (the sparser side) and compare each with the p-th
powers next to it, in exact integer arithmetic (gmpy2).  From that one pass we get

* the census of every c <= C written as a difference of two perfect powers <= N_census (H1),
* Pillai-normalised events u = |a^q - b^p| / max^(1 - 1/p - 1/q) <= U (H2, counting law),
* the smallest gap in each dyadic block [2^k, 2^(k+1)) (H3, gap growth),

and H4 checks Pillai's condition for Waring's g(k).  Pre-registration: docs/research/PILLAI_PREREG.md.
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import gmpy2
from gmpy2 import mpz

PRIMES = [p for p in range(2, 68) if all(p % d for d in range(2, int(p ** 0.5) + 1))]


def pair_list(qmax=67):
    ps = [p for p in PRIMES if p <= qmax]
    return [(p, q) for i, q in enumerate(ps) for p in ps[:i]]


def pair_bound(p, q, ncap, budget, n23):
    """Largest value searched for the pair (p, q): 10^21 for (2,3), else min(ncap, budget^q)."""
    if (p, q) == (2, 3):
        return n23
    return min(ncap, mpz(budget) ** q)


def _scan(args):
    """Walk a in [a0, a1) for the pair p < q (A = a^q); return census rows, events, block minima."""
    p, q, a0, a1, N, ncensus, C, X0, alo, U = args
    e = 1.0 - 1.0 / p - 1.0 / q
    census, events, blocks = [], [], {}
    for a in range(a0, a1):
        A = mpz(a) ** q
        if A > N:
            break
        lo = gmpy2.iroot(max(A - C, mpz(1)), p)[0]
        hi = gmpy2.iroot(A + C, p)[0] + 1
        b0 = gmpy2.iroot(A, p)[0]
        cand = range(int(max(lo, 2)), int(hi) + 1) if A <= ncensus + C else (int(b0), int(b0) + 1)
        for b in cand:
            if b < 2:
                continue
            B = mpz(b) ** p
            d = A - B
            if d == 0:
                continue
            M = A if A > B else B
            if M > N:
                continue
            ad = abs(d)
            if ad <= C and M <= ncensus:
                census.append((int(A), q, a, int(B), p, b))
            if b in (b0, b0 + 1):
                lu = math.log(ad) - e * math.log(M)          # ln u
                k = M.bit_length() - 1
                old = blocks.get(k)
                if old is None or ad < old[0]:
                    blocks[k] = (int(ad), a, b, int(d > 0), lu)
                if M >= X0 and a >= alo and lu <= math.log(U):
                    events.append((a, b, int(d > 0), lu, math.log(M)))
    # block minima per pair also need min u (not min |d|) for H3b
    return census, events, blocks


def _scan_u(args):
    """Per dyadic block, the smallest normalised gap u over (2,3) pairs (for H3b)."""
    a0, a1, N = args
    best = {}
    for a in range(a0, a1):
        A = mpz(a) ** 3
        if A > N:
            break
        b0 = gmpy2.isqrt(A)
        for b in (b0, b0 + 1):
            if b < 2:
                continue
            B = b * b
            d = A - B
            if d == 0:
                continue
            M = max(A, B)
            if M > N:
                continue
            lu = math.log(abs(d)) - math.log(M) / 6
            k = M.bit_length() - 1
            if k not in best or lu < best[k][0]:
                best[k] = (lu, a, int(b))
    return best


def same_exponent_census(C):
    """a^p - b^p = c <= C (a > b >= 2): only small bases can work."""
    rows = []
    for p in PRIMES:
        b = 2
        while (b + 1) ** p - b ** p <= C:
            a = b + 1
            while a ** p - b ** p <= C:
                rows.append((a ** p, p, a, b ** p, p, b))
                a += 1
            b += 1
    return rows


def waring_condition(kmax):
    """Pillai's condition for g(k) = 2^k + floor((3/2)^k) - 2: 2^k {(3/2)^k} + floor((3/2)^k) <= 2^k."""
    fails, closest = [], None
    t3, t2 = 1, 1
    for k in range(1, kmax + 1):
        t3 *= 3
        t2 *= 2
        qk, r = divmod(t3, t2)            # (3/2)^k = qk + r / 2^k
        slack = t2 - r - qk               # >= 0  <=>  condition holds
        if slack < 0:
            fails.append(k)
        if k >= 6:
            # how close: slack relative to 2^k, in log10
            rel = math.log10(slack) - k * math.log10(2) if slack > 0 else -999.0
            if closest is None or rel < closest[1]:
                closest = (k, rel)
    return fails, closest


def run(out=None, quick=False, workers=4):
    t0 = time.time()
    if quick:
        n23, ncap, budget, C, ncensus = mpz(10) ** 13, mpz(10) ** 20, 20000, 1000, mpz(10) ** 13
    else:
        n23, ncap, budget, C, ncensus = mpz(10) ** 21, mpz(10) ** 40, 10 ** 7, 10 ** 4, mpz(10) ** 21
    X0, alo, U = mpz(10) ** 6, 32, 16.0
    jobs, meta = [], {}
    for p, q in pair_list():
        N = pair_bound(p, q, ncap, budget, n23)
        amax = int(gmpy2.iroot(N, q)[0])
        meta[(p, q)] = (N, amax)
        step = max(1, (amax - 1) // (workers * 4) + 1) if amax > 200000 else amax
        for a0 in range(2, amax + 1, step):
            jobs.append(((p, q), (p, q, a0, min(a0 + step, amax + 1), N, ncensus, C, X0, alo, U)))
    census = same_exponent_census(C)
    events = {pq: [] for pq in meta}
    blocks = {}
    with ProcessPoolExecutor(workers) as ex:
        for (pq, _), res in zip(jobs, ex.map(_scan, [j[1] for j in jobs], chunksize=1)):
            c, ev, bl = res
            census += c
            events[pq] += ev
            for k, v in bl.items():
                old = blocks.get(k)
                if old is None or v[0] < old[0]:
                    blocks[k] = (v[0], pq) + v[1:]
        a23 = meta[(2, 3)][1]
        st = (a23 - 1) // (workers * 4) + 1
        ublocks = {}
        for res in ex.map(_scan_u, [(a0, min(a0 + st, a23 + 1), n23) for a0 in range(2, a23 + 1, st)]):
            for k, v in res.items():
                if k not in ublocks or v[0] < ublocks[k][0]:
                    ublocks[k] = v
    t_scan = time.time() - t0

    # ---- H1 census (distinct value pairs) ----
    seen = {}
    for A, x, a, B, y, b in census:
        big, small = (A, B) if A > B else (B, A)
        c = big - small
        key = (big, small)
        if key not in seen:
            seen[key] = (c, big, small, f"{a}^{x}" if A > B else f"{b}^{y}", f"{b}^{y}" if A > B else f"{a}^{x}")
    by_c = {}
    for c, big, small, s1, s2 in seen.values():
        by_c.setdefault(c, []).append((big, small, s1, s2))
    reps = {c: len(v) for c, v in by_c.items()}
    # mixed = solutions not of the form square - square (Pillai's interesting part)
    mixed = {}
    for c, v in by_c.items():
        for big, small, s1, s2 in v:
            if not (gmpy2.is_square(big) and gmpy2.is_square(small)):
                mixed.setdefault(c, []).append((big, small, s1, s2))
    none = [c for c in range(1, C + 1) if c not in reps]
    largest = {c: max(v)[:4] for c, v in mixed.items()}
    a23 = meta[(2, 3)][1]
    h1 = dict(C=C, bound=str(ncensus), n_value_pairs=len(seen), n_c_represented=len(reps),
              no_solution=none, n_no_solution=len(none),
              n_mixed_c=len(mixed),
              expected_missed_beyond_bound={str(cc): 2 * cc / math.sqrt(a23) for cc in (10, 100, 1000, C)},
              reps_by_c={str(c): reps.get(c, 0) for c in range(1, C + 1)},
              mixed_by_c={str(c): len(mixed.get(c, [])) for c in range(1, C + 1)},
              largest_mixed={str(c): [str(x) for x in largest[c]] for c in sorted(largest) if c <= 100})

    # ---- H2 counting law ----
    from scipy import stats
    rows, pooled_o, pooled_e, all_u = [], 0, 0.0, []
    for (p, q), (N, amax) in meta.items():
        a_lo = max(alo, int(gmpy2.iroot(X0, q)[0]) + 1)
        if a_lo > amax:
            continue
        # exact model sum over bases a in [a_lo, amax]: sum 2U/(p a)
        exp_n = 2 * U / p * (_harm(amax) - _harm(a_lo - 1))
        ev = [e for e in events[(p, q)]]
        obs = len(ev)
        us = [math.exp(e[3]) for e in ev]
        row = dict(p=p, q=q, bound_log10=round(float(gmpy2.log10(N)), 2), a_lo=a_lo, a_hi=amax,
                   expected=round(exp_n, 3), observed=obs,
                   ratio=round(obs / exp_n, 4) if exp_n else None,
                   poisson_p=_poisson_two_sided(obs, exp_n),
                   by_U={str(uu): sum(1 for x in us if x <= uu) for uu in (0.25, 0.5, 1, 2, 4, 8, 16)},
                   min_u=min(us) if us else None, tested=exp_n >= 20)
        if exp_n >= 20:
            pooled_o += obs
            pooled_e += exp_n
        all_u += us
        rows.append(row)
    ks = stats.kstest([x / U for x in all_u], "uniform")
    tested = [r for r in rows if r["tested"]]
    h2_pass = (all(0.85 <= r["ratio"] <= 1.15 and r["poisson_p"] > 0.01 for r in tested)
               and 0.95 <= pooled_o / pooled_e <= 1.05 and ks.pvalue > 0.01)
    # small-u check: is the density flat all the way down?  (counts with u <= 1/4, 1/2, 1 vs model)
    small = {}
    for uu in (0.25, 0.5, 1, 2, 4):
        o = sum(r["by_U"][str(uu)] for r in tested)
        small[str(uu)] = dict(observed=o, expected=round(pooled_e * uu / U, 2))
    h2 = dict(U=U, X0=str(X0), a_min=alo, rows=rows, pooled_observed=pooled_o,
              pooled_expected=round(pooled_e, 2), pooled_ratio=round(pooled_o / pooled_e, 4),
              ks_uniform_p=float(ks.pvalue), ks_D=float(ks.statistic), small_u=small, passed=bool(h2_pass))

    # ---- H3 gap growth ----
    ks_ = sorted(k for k in blocks if k < 70)
    # include square-square gaps (smallest consecutive-square gap in block)
    mk = {}
    for k in ks_:
        sq = 2 * int(gmpy2.isqrt(mpz(2) ** k - 1)) + 3
        g, pq = blocks[k][0], blocks[k][1]
        mk[k] = (g, list(pq)) if g < sq else (sq, [2, 2])
    sel = [k for k in mk if 30 <= k < 70]
    import numpy as np
    xs = np.array([k * math.log(2) for k in sel])
    ys = np.array([math.log(mk[k][0]) for k in sel])
    slope, icpt = np.polyfit(xs, ys, 1)
    # H3b: min u per block over (2,3) pairs vs Exp(rate ln2/3)
    ub = sorted(k for k in ublocks if 30 <= k < 70)
    umins = [math.exp(ublocks[k][0]) for k in ub]
    rate = 2 * math.log(2) / 6
    ks3 = stats.kstest(umins, "expon", args=(0, 1 / rate))
    run_min = []
    for k in sorted(mk):
        run_min.append(min(mk[j][0] for j in mk if j >= k))
    h3 = dict(blocks={str(k): dict(gap=mk[k][0], pair=mk[k][1]) for k in sorted(mk)},
              running_min_from_k={str(k): r for k, r in zip(sorted(mk), run_min)},
              slope=float(slope), intercept=float(icpt), slope_window=[30, 69],
              umin_23={str(k): math.exp(ublocks[k][0]) for k in sorted(ublocks)},
              ks_exp_p=float(ks3.pvalue), ks_exp_D=float(ks3.statistic), exp_rate=rate,
              mean_umin=float(np.mean(umins)), model_mean=1 / rate,
              passed=bool(0.14 <= slope <= 0.19 and ks3.pvalue > 0.01))

    # ---- H4 Waring ----
    kmax = 2000 if quick else 10000
    fails, closest = waring_condition(kmax)
    h4 = dict(kmax=kmax, fails=fails, closest_k=closest[0], closest_log10_rel_slack=closest[1],
              passed=not fails)

    res = dict(study="P8 Pillai", seconds_scan=round(t_scan, 1), seconds=round(time.time() - t0, 1),
               quick=quick, H1=h1, H2=h2, H3=h3, H4=h4,
               events={f"{p},{q}": [[a, b, s, lu, lm] for a, b, s, lu, lm in v]
                       for (p, q), v in events.items() if v})
    if out:
        import os
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "raw.json"), "w") as f:
            json.dump(res, f)
    return res


def _harm(n):
    if n <= 0:
        return 0.0
    if n < 10 ** 6:
        return math.fsum(1.0 / i for i in range(1, n + 1))
    g = 0.5772156649015329
    return math.log(n) + g + 1 / (2 * n) - 1 / (12 * n * n)


def _poisson_two_sided(k, mu):
    from scipy import stats
    if mu <= 0:
        return 1.0
    lo = stats.poisson.cdf(k, mu)
    hi = stats.poisson.sf(k - 1, mu)
    return float(min(1.0, 2 * min(lo, hi)))


def summary(res):
    h1, h2, h3, h4 = res["H1"], res["H2"], res["H3"], res["H4"]
    lines = [f"P8 Pillai  ({res['seconds']} s)",
             f"H1 census c<={h1['C']}, values <= {h1['bound']}: {h1['n_c_represented']} c represented, "
             f"{h1['n_no_solution']} with none; first: {h1['no_solution'][:12]}",
             f"H2 pooled obs/exp = {h2['pooled_observed']}/{h2['pooled_expected']} = {h2['pooled_ratio']}, "
             f"KS uniform p = {h2['ks_uniform_p']:.3g}  -> {'PASS' if h2['passed'] else 'FAIL'}"]
    for r in h2["rows"]:
        if r["tested"]:
            lines.append(f"   ({r['p']},{r['q']}) to 10^{r['bound_log10']}: obs {r['observed']} exp {r['expected']} "
                         f"ratio {r['ratio']} p={r['poisson_p']:.3g}")
    lines.append(f"H3 slope {h3['slope']:.4f} (model 1/6), KS exp p = {h3['ks_exp_p']:.3g}, mean u_min "
                 f"{h3['mean_umin']:.2f} vs {h3['model_mean']:.2f} -> {'PASS' if h3['passed'] else 'FAIL'}")
    lines.append(f"H4 Waring k<={h4['kmax']}: failures {h4['fails']} -> {'PASS' if h4['passed'] else 'FAIL'}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    r = run(out=sys.argv[1] if len(sys.argv) > 1 else None, quick="--quick" in sys.argv)
    print(summary(r))


def extend_23(a_from=10 ** 7, a_to=10 ** 8, workers=4, U=16.0):
    """Follow-up (after the pre-registered run): (2,3) events and block minima for cube bases in [a_from, a_to]."""
    N = mpz(a_to) ** 3
    st = (a_to - a_from) // (workers * 8) + 1
    jobs = [(2, 3, a0, min(a0 + st, a_to + 1), N, mpz(0), 0, mpz(1), a_from, U)
            for a0 in range(a_from, a_to + 1, st)]
    ujobs = [(a0, min(a0 + st, a_to + 1), N) for a0 in range(a_from, a_to + 1, st)]
    events, ublocks = [], {}
    with ProcessPoolExecutor(workers) as ex:
        for _, ev, _ in ex.map(_scan, jobs):
            events += ev
        for res in ex.map(_scan_u, ujobs):
            for k, v in res.items():
                if k not in ublocks or v[0] < ublocks[k][0]:
                    ublocks[k] = v
    exp_n = 2 * U / 2 * (_harm(a_to) - _harm(a_from - 1))
    # blocks fully inside the range
    kmin = (mpz(a_from) ** 3).bit_length()
    kmax = N.bit_length() - 2
    full = {k: math.exp(v[0]) for k, v in ublocks.items() if kmin <= k <= kmax}
    return dict(a_from=a_from, a_to=a_to, U=U, observed=len(events), expected=exp_n,
                poisson_p=_poisson_two_sided(len(events), exp_n),
                by_U={str(uu): sum(1 for e in events if math.exp(e[3]) <= uu) for uu in (0.25, 0.5, 1, 2, 4, 8, 16)},
                events=[[a, b, s, lu, lm] for a, b, s, lu, lm in events], umin_blocks={str(k): v for k, v in full.items()})


def _scan_census(args):
    """All pairs a^q vs b^p (p < q prime) with 0 < |difference| <= C, d = 2 mod 4, values <= N."""
    p, q, a0, a1, N, C = args
    out = []
    for a in range(a0, a1):
        A = mpz(a) ** q
        if A > N + C:
            break
        lo = max(gmpy2.iroot(max(A - C, mpz(1)), p)[0], mpz(2))
        hi = gmpy2.iroot(A + C, p)[0] + 1
        b = lo
        while b <= hi:
            B = b ** p
            d = A - B
            ad = abs(d)
            if 0 < ad <= C and (ad & 3) == 2 and max(A, B) <= N:
                out.append((int(max(A, B)), int(min(A, B)), int(ad), int((p, q) == (2, 3))))
            b += 1
    return out


MORDELL_MODULI = (27, 25, 49, 13)
MORDELL_MODULI_WIDE = (27, 25, 49, 169, 19, 31, 37, 43, 121)   # prime powers, each prime once


def moduli_up_to(P):
    """Prime-power moduli for the local factor, every prime <= P once: 27, 25, 49, 121, 169, then p."""
    out = []
    for p in PRIMES + [q for q in range(71, 400) if all(q % d for d in range(2, int(q ** 0.5) + 1))]:
        if p == 2 or p > P:
            continue
        out.append(27 if p == 3 else p * p if p <= 13 else p)
    return tuple(out)


def mordell_local_factor(cs, moduli=MORDELL_MODULI):
    """f(c) = prod_m  m^-1 #{(x, y) mod m : y^2 - x^3 = c}  (mean 1 over c mod m), for each c in cs."""
    import numpy as np
    f = np.ones(len(cs))
    for m in moduli:
        x = np.arange(m)
        h = np.zeros(m)
        for y in range(m):
            np.add.at(h, (y * y - x ** 3) % m, 1)
        f *= (h / m)[cs % m]
    return f


def occupancy(C=10 ** 6, N=None, workers=4, nbins=15, lo_edge=1000, top_from=None, scan_P=None):
    """H5: census of c <= C, c = 2 mod 4, as differences of perfect powers <= N; occupancy law."""
    N = mpz(10) ** 21 if N is None else mpz(N)
    jobs = []
    for p, q in pair_list():
        amax = int(gmpy2.iroot(N + C, q)[0]) + 1
        if amax < 2:
            continue
        step = max(1, (amax - 1) // (workers * 4) + 1) if amax > 200000 else amax
        for a0 in range(2, amax + 1, step):
            jobs.append((p, q, a0, min(a0 + step, amax + 1), N, C))
    pd = {}
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(_scan_census, jobs, chunksize=1):
            for t in res:
                pd[t[:3]] = max(pd.get(t[:3], 0), t[3])
    # same odd exponent: a^p - b^p
    for p in PRIMES[1:]:
        b = 2
        while (b + 1) ** p - b ** p <= C:
            a = b + 1
            while a ** p - b ** p <= C:
                d = a ** p - b ** p
                if d % 4 == 2:
                    pd.setdefault((a ** p, b ** p, d), 0)
                a += 1
            b += 1
    import numpy as np
    n_pairs = len(pd)
    ds = np.fromiter((k[2] for k in pd), dtype=np.int64, count=n_pairs)
    ds23 = np.fromiter((k[2] for k, v in pd.items() if v), dtype=np.int64)
    del pd
    ds.sort()
    ds23.sort()
    rep = np.zeros(C + 1, bool)
    rep[ds] = True
    edges = np.unique(np.round(np.geomspace(lo_edge, C, nbins + 1)).astype(np.int64))
    rows = []
    worst = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        cs = np.arange(lo + (2 - lo) % 4, hi, 4, dtype=np.int64)
        dsb = ds[np.searchsorted(ds, lo):np.searchsorted(ds, hi)]
        npairs = len(dsb)
        lam = npairs / len(cs)
        obs = float(rep[cs].mean())
        pred = 1 - math.exp(-lam)
        # residue heterogeneity: lambda per class mod 3*5*7*8 = 840 (only classes = 2 mod 4)
        cnt_c = np.bincount(cs % 840, minlength=840)
        cnt_d = np.bincount(dsb % 840, minlength=840)
        pred_het = sum(cnt_c[r] * (1 - math.exp(-cnt_d[r] / cnt_c[r])) for r in range(840) if cnt_c[r]) / len(cs)
        # post hoc (A3): (2,3) pairs carry the Mordell local factor f(c); other pairs placed uniformly
        n23 = int(np.searchsorted(ds23, hi) - np.searchsorted(ds23, lo))

        def share(mods):
            f = mordell_local_factor(cs, mods)
            f /= f.mean()
            v = f.var()
            f *= n23 / len(cs)
            f += (npairs - n23) / len(cs)
            np.negative(f, out=f)
            np.exp(f, out=f)
            return float(1 - f.mean()), v

        pred_loc, fvar = share(MORDELL_MODULI)
        pred_wide, _ = share(MORDELL_MODULI_WIDE)
        var_pred = 1 + (n23 / len(cs)) ** 2 * fvar / lam if lam else None
        scan = {str(P): share(moduli_up_to(P))[0] for P in (scan_P or ())}
        worst = max(worst, abs(obs - pred))
        Prule = math.sqrt(lo * hi) ** (1 / 6)
        pred_rule = share(moduli_up_to(Prule))[0]
        rows.append(dict(lo=int(lo), hi=int(hi), n_c=len(cs), pairs=npairs, pairs23=n23, lam=lam, observed=obs,
                         P_rule=Prule, predicted_rule=pred_rule,
                         predicted=pred, predicted_by_residue=pred_het, predicted_local=pred_loc,
                         predicted_local_wide=pred_wide, predicted_by_cutoff=scan, var_over_mean_local=var_pred,
                         se=math.sqrt(obs * (1 - obs) / len(cs))))
        del cs
    n_none = int((~rep[2::4]).sum())
    RC = {str(10 ** k): int(rep[:10 ** k + 1].sum()) for k in range(2, int(math.log10(C)) + 1)}
    pairsC = {str(10 ** k): int(np.searchsorted(ds, 10 ** k, side="right")) for k in range(2, int(math.log10(C)) + 1)}
    none_first = [int(c) for c in range(2, min(C, 5000), 4) if not rep[c]][:60]
    # diagnostics on the top range: multiplicity vs Poisson, and lambda by residue class
    t0 = C // 10 if top_from is None else top_from
    t0 += (2 - t0) % 4
    dtop = ds[np.searchsorted(ds, t0):]
    n_top = len(range(t0, C + 1, 4))
    vals, counts = np.unique(dtop, return_counts=True)
    lam_top = len(dtop) / n_top
    mult = {str(k): int(np.sum(counts == k)) for k in range(1, 6)}
    mult["0"] = int(n_top - len(vals))
    pois = {str(k): float(n_top * math.exp(-lam_top) * lam_top ** k / math.factorial(k)) for k in range(0, 6)}
    var_top = float((counts.astype(float) ** 2).sum() / n_top - lam_top ** 2)
    by_mod = {}
    for mod in (3, 5, 7, 8, 9, 16, 27, 25, 32, 49, 13):
        nc = np.zeros(mod)
        L = 4 * mod // math.gcd(4, mod)
        base = np.arange(t0, t0 + L, 4)
        full, rem = divmod(n_top, L // 4)
        for c in base:
            nc[c % mod] += full
        for c in base[:rem]:
            nc[c % mod] += 1
        nd = np.bincount(dtop % mod, minlength=mod)
        by_mod[str(mod)] = {str(r): float(nd[r] / nc[r] / lam_top) for r in range(mod) if nc[r] > 50}
    # model variance/mean on the top range: 1 + lam23^2 var(f) / lam (f sampled on every 11th c)
    c2t = np.arange(t0, C + 1, 44, dtype=np.int64)     # step 4*11: coprime to the moduli
    ft = mordell_local_factor(c2t)
    ft = ft / ft.mean()
    n23t = int(len(ds23) - np.searchsorted(ds23, t0))
    lam23 = n23t / n_top
    var_model_top = 1 + lam23 ** 2 * ft.var() / lam_top
    return dict(C=C, bound=str(N), n_pairs=n_pairs, top_lambda=float(lam_top), top_multiplicity=mult,
                top_poisson=pois, top_lambda_by_residue=by_mod, top_var_over_mean=var_top / lam_top,
                top_var_over_mean_model=float(var_model_top), top_from=int(t0), n_represented=int(rep.sum()),
                n_no_solution_2mod4=n_none, share_no_solution_of_all_c=n_none / C,
                rows=rows, worst_abs_error=worst,
                worst_rule_z=max(abs(r['observed'] - r['predicted_rule']) / r['se'] for r in rows),
                worst_local_error=max(abs(r['observed'] - r['predicted_local']) for r in rows),
                passed=bool(worst <= 0.03), R_of_C=RC, pairs_of_C=pairsC, no_solution_first=none_first)


def study(out, quick=False, workers=4):
    """Everything in study P8: H1-H4 (run), (2,3) extension, H5 occupancy + hold-outs H5', H5''; JSON + figures."""
    import os
    os.makedirs(out, exist_ok=True)
    res = run(out=None, quick=quick, workers=workers)
    if quick:
        res["ext23"] = None
        res["H5"] = occupancy(C=10 ** 5, workers=workers, nbins=8)
        res["H5_holdout"] = occupancy(C=4 * 10 ** 5, workers=workers, nbins=4, lo_edge=10 ** 5, top_from=10 ** 5)
        res["H5_holdout2"] = None
        res["H5_holdout3"] = None
        res["H6_window"] = occupancy_window(Clo=10 ** 6, L=10 ** 6, workers=workers, scan_P=(13, 31))
    else:
        ext = extend_23(workers=workers)
        res["ext23"] = {k: v for k, v in ext.items() if k != "events"}
        scan = (3, 7, 13, 19, 31, 61, 151)
        res["H5"] = occupancy(C=10 ** 6, workers=workers, scan_P=scan)
        res["H5_holdout"] = occupancy(C=4 * 10 ** 6, workers=workers, nbins=4, lo_edge=10 ** 6, top_from=10 ** 6)
        res["H5_holdout2"] = occupancy(C=10 ** 8, workers=workers, nbins=6, lo_edge=4 * 10 ** 6, top_from=10 ** 7,
                                       scan_P=scan)
        res["H5_holdout3"] = occupancy(C=4 * 10 ** 8, workers=workers, nbins=4, lo_edge=10 ** 8, top_from=10 ** 8,
                                       scan_P=(13, 31))
        res["H5_holdout3"]["passed_rule"] = bool(res["H5_holdout3"]["worst_rule_z"] <= 3)
        res["H6_window"] = occupancy_window(workers=workers)          # A6: c in [1e10, 1e10 + 4e8]
    for key in ("H5_holdout", "H5_holdout2"):
        h = res[key]
        if h:
            h["passed_local"] = bool(all(abs(r["observed"] - r["predicted_local"]) <= 3 * r["se"] for r in h["rows"])
                                     and abs(h["top_var_over_mean"] - h["top_var_over_mean_model"]) <= 0.02)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f)
    from .pillai_figs import make
    make(res, out)
    return res


def _scan_window(args):
    """Pairs a^q vs b^p (p < q prime) with Clo <= |difference| <= Chi, difference = 2 mod 4, values <= N."""
    p, q, a0, a1, N, Clo, Chi = args
    out = []
    for a in range(a0, a1):
        A = mpz(a) ** q
        if A > N + Chi:
            break
        rngs = [(A + Clo, A + Chi)]
        if A - Clo >= 1:
            rngs.append((max(A - Chi, mpz(1)), A - Clo))
        for lo, hi in rngs:
            b = max(gmpy2.iroot(lo, p)[0], mpz(2))
            bh = gmpy2.iroot(hi, p)[0] + 1
            while b <= bh:
                B = b ** p
                ad = abs(A - B)
                if Clo <= ad <= Chi and (ad & 3) == 2 and max(A, B) <= N:
                    out.append((int(max(A, B)), int(min(A, B)), int(ad), int((p, q) == (2, 3))))
                b += 1
    return out


def occupancy_window(Clo=10 ** 10, L=4 * 10 ** 8, N=None, workers=4, nbins=2,
                     scan_P=(13, 19, 31, 61, 97, 151)):
    """H6: occupancy of c = 2 mod 4 in the window [Clo, Clo + L] (no census below Clo needed)."""
    import numpy as np
    N = mpz(10) ** 21 if N is None else mpz(N)
    Chi = Clo + L
    jobs = []
    for p, q in pair_list():
        amax = int(gmpy2.iroot(N + Chi, q)[0]) + 1
        step = max(1, (amax - 1) // (workers * 8) + 1) if amax > 200000 else amax
        for a0 in range(2, amax + 1, step):
            jobs.append((p, q, a0, min(a0 + step, amax + 1), N, Clo, Chi))
    pd = {}
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(_scan_window, jobs, chunksize=1):
            for t in res:
                pd[t[:3]] = max(pd.get(t[:3], 0), t[3])
    for p in PRIMES[1:]:                                    # same odd exponent
        b = 2
        while (b + 1) ** p - b ** p <= Chi:
            a = int(gmpy2.iroot(b ** p + Clo, p)[0])
            while a ** p - b ** p <= Chi:
                d = a ** p - b ** p
                if a > b and d >= Clo and d % 4 == 2:
                    pd.setdefault((a ** p, b ** p, d), 0)
                a += 1
            b += 1
    n_pairs = len(pd)
    ds = np.fromiter((k[2] - Clo for k in pd), dtype=np.int64, count=n_pairs)
    ds23 = np.fromiter((k[2] - Clo for k, v in pd.items() if v), dtype=np.int64)
    del pd
    ds.sort()
    ds23.sort()
    rep = np.zeros(L + 1, bool)
    rep[ds] = True
    edges = np.linspace(0, L + 1, nbins + 1).astype(np.int64)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        first = lo + (2 - (Clo + lo)) % 4
        cs = np.arange(first, hi, 4, dtype=np.int64)
        npairs = int(np.searchsorted(ds, hi) - np.searchsorted(ds, lo))
        n23 = int(np.searchsorted(ds23, hi) - np.searchsorted(ds23, lo))
        lam = npairs / len(cs)
        obs = float(rep[cs].mean())
        cabs = cs + Clo

        def share(mods):
            f = mordell_local_factor(cabs, mods)
            f /= f.mean()
            f *= n23 / len(cs)
            f += (npairs - n23) / len(cs)
            np.negative(f, out=f)
            np.exp(f, out=f)
            return float(1 - f.mean())

        Prule = (float(Clo + lo) * float(Clo + hi)) ** (1 / 12)
        se = math.sqrt(obs * (1 - obs) / len(cs))
        row = dict(lo=int(Clo + lo), hi=int(Clo + hi), n_c=len(cs), pairs=npairs, pairs23=n23, lam=lam,
                   observed=obs, se=se, predicted=1 - math.exp(-lam), P_rule=Prule,
                   predicted_rule=share(moduli_up_to(Prule)),
                   predicted_by_cutoff={str(P): share(moduli_up_to(P)) for P in scan_P})
        row["z_rule"] = (obs - row["predicted_rule"]) / se
        row["z_by_cutoff"] = {k: (obs - v) / se for k, v in row["predicted_by_cutoff"].items()}
        row["z_independent"] = (obs - row["predicted"]) / se
        rows.append(row)
        del cs, cabs
    return dict(Clo=Clo, L=L, bound=str(N), n_pairs=n_pairs, rows=rows,
                passed_rule=bool(all(abs(r["z_rule"]) <= 3 for r in rows)))
