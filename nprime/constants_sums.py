"""Phase 6, K3: formula search over sums and nested forms, with a larger null run.

The first search (nprime.constants) tried products of powers only. Here the space is
    m1 + m2  and  m1 - m2,
with m1 = (p/q) * pi^a e^b phi^c 2^d 3^f (|exponents| <= 2, p, q <= 4) and m2 a monomial with no
rational factor, about 1.1e8 values each sign. Nested forms are covered by also matching t^2, t^3
and 1/t (square roots, cube roots and reciprocals of sums). Each (target, transform) test gets a
null p-value from 20,000 random look-alike targets of the same size, and Holm's correction across
all tests. Controls: pi^2/6 + 1 and e - phi (in the space by construction) must be found.
    python -m nprime.constants_sums -> docs/results/K3_sums.json
"""
import json, math, time, itertools
import numpy as np
from .constants import catalogue, by_sym, SEARCH_TARGETS, _base_values

BASES = ["π", "e", "φ", "2", "3"]
E = 2
RATS = sorted({(p, q) for p in range(1, 5) for q in range(1, 5) if math.gcd(p, q) == 1})


def monomials(with_rat):
    bv = _base_values(); logs = np.array([math.log(bv[b]) for b in BASES])
    grid = np.array(list(itertools.product(range(-E, E + 1), repeat=len(BASES))))
    mono = np.exp(grid @ logs)
    if not with_rat:
        return mono, grid, [(1, 1)] * len(mono)
    vals, g, r = [], [], []
    for p, q in RATS:
        vals.append(mono * p / q); g.append(grid); r += [(p, q)] * len(mono)
    return np.concatenate(vals), np.concatenate(g), r


def build():
    a, ga, ra = monomials(True); b, gb, _ = monomials(False)
    S = (a[:, None] + b[None, :]).ravel(); D = (a[:, None] - b[None, :]).ravel()
    V = np.concatenate([S, D]); V = V[V > 0]
    return np.sort(V), (a, ga, ra, b, gb)


def describe(x, parts):
    a, ga, ra, b, gb = parts
    def mono(g, r):
        s = [f"{r[0]}/{r[1]}" if r[1] != 1 else (str(r[0]) if r[0] != 1 else "")]
        s += [(n if e == 1 else f"{n}^{e}") for n, e in zip(BASES, g) if e]
        return "·".join(t for t in s if t) or "1"
    best = None
    for sgn in (1, -1):
        t = (x - a) * sgn          # b = sgn*(x - a)
        j = np.searchsorted(np.sort(b), t)
        bs = np.sort(b); order = np.argsort(b)
        j = np.clip(j, 1, len(bs) - 1)
        for jj in (j - 1, j):
            err = np.abs(bs[jj] - t); i = int(np.argmin(err))
            if best is None or err[i] < best[0]:
                best = (err[i], i, int(order[jj[i]]), sgn)
    _, i, k, sgn = best
    return f"{mono(ga[i], ra[i])} {'+' if sgn == 1 else '−'} {mono(gb[k], (1, 1))}"


def nearest(V, t):
    i = np.clip(np.searchsorted(V, t), 1, len(V) - 1)
    return np.minimum(np.abs(V[i] - t), np.abs(V[i - 1] - t)) / np.abs(t)


def run(n_random=20000, seed=3):
    t0 = time.time()
    V, parts = build()
    C = by_sym(catalogue()); bv = _base_values()
    targets = {k: (C[k]["value"], C[k]["unc"]) for k in SEARCH_TARGETS if k in C}
    targets["control π²/6 + 1"] = (math.pi ** 2 / 6 + 1, 0.0)
    targets["control e − φ"] = (math.e - bv["φ"], 0.0)
    rng = np.random.default_rng(seed); rows = []
    for name, (v, u) in targets.items():
        for tr, f in (("t", lambda x: x), ("t²", lambda x: x * x), ("t³", lambda x: x ** 3), ("1/t", lambda x: 1 / x)):
            tv = f(v); floor = max(u / v, 2e-15) * (2 if tr == "t²" else 3 if tr == "t³" else 1)
            err = float(nearest(V, np.array([tv]))[0]); eff = max(err, floor)
            rnd = tv * 10 ** rng.uniform(-0.5, 0.5, n_random)
            hits = int((np.maximum(nearest(V, rnd), floor) <= eff).sum())
            p = max(hits, 0.5) / n_random
            rows.append(dict(target=name, transform=tr, value=tv, relerr=err, random_hits=hits, p=p,
                             formula=describe(tv, parts) if err < 1e-6 else None))
    ps = np.array([r["p"] for r in rows]); m = len(ps); order = np.argsort(ps); run_ = 0.0; adj = np.empty(m)
    for rank, j in enumerate(order):
        run_ = max(run_, min(1.0, (m - rank) * ps[j])); adj[j] = run_
    for r, a in zip(rows, adj):
        r["p_holm"] = float(a)
    sig = [r for r in rows if r["p_holm"] < 0.05]
    return dict(space_size=int(len(V)), tests=m, significant=sig, rows=rows, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    r = run()
    json.dump(r, open("docs/results/K3_sums.json", "w"), indent=1, ensure_ascii=False)
    print(r["space_size"], r["tests"], r["seconds"])
    for s in r["significant"]: print("SIG", s["target"], s["transform"], s["relerr"], s["formula"], s["p_holm"])
    for x in sorted(r["rows"], key=lambda x: x["p"])[:12]: print(x["target"], x["transform"], f"{x['relerr']:.2e}", x["random_hits"], x["p_holm"])
