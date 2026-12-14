"""Study TG double-check: independent re-scoring and robustness (run after scoring).

    python -m nprime.time_graded_check OUTPIG OUTHMC RESULT.json

* Re-scores G0-G2 with separate code (own ranks, normal equations, own resampler).
* Seed sensitivity: the G1 upper end under five other bootstrap seeds.
* Leave-one-subject-out range of the steady coefficient.
* Variant (not registered): per-subject slopes, sign counts.
"""
import json
import os
import sys

import numpy as np


def ranks(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[o] = np.arange(1, len(a) + 1)
    for v in np.unique(a):                       # average ties
        m = a == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return (r - r.mean()) / (r.std() or 1)


def load(out, keys=("lnNT", "D30", "steady", "fast", "power")):
    S = []
    for p in sorted(os.listdir(out)):
        if not p.endswith(".json"):
            continue
        ws = [w for w in json.load(open(os.path.join(out, p))).get("windows", [])
              if all(np.isfinite(w[k]) for k in keys)]
        if len(ws) >= 4:
            S.append({k: ranks([w[k] for w in ws]) for k in keys})
    return S


def beta(S, xs):
    Y = np.concatenate([s["lnNT"] for s in S])
    X = np.stack([np.concatenate([s[x] for s in S]) for x in xs], 1)
    return np.linalg.solve(X.T @ X, X.T @ Y)


def ci(S, xs, seed, n=10000):
    rng = np.random.default_rng(seed)
    B = [beta([S[i] for i in rng.integers(0, len(S), len(S))], xs) for _ in range(n)]
    return np.percentile(np.array(B), [2.5, 97.5], axis=0)


def check(out):
    S = load(out)
    D = dict(subjects=len(S))
    D["guard_r"] = float(np.mean(np.concatenate([s["D30"] * s["steady"] for s in S])))
    b = beta(S, ("D30", "steady"))
    c = ci(S, ("D30", "steady"), 20261214)
    D.update(b_D30=float(b[0]), b_steady=float(b[1]), ci_D30=c[:, 0].tolist(), ci_steady=c[:, 1].tolist())
    D["seed_upper_steady"] = {s: float(ci(S, ("D30", "steady"), s, 4000)[1, 1]) for s in (1, 2, 3, 4, 5)}
    loo = [beta(S[:i] + S[i + 1:], ("D30", "steady"))[1] for i in range(len(S))]
    D["loo_steady_range"] = [float(min(loo)), float(max(loo))]
    sl = []
    for s in S:
        X = np.stack([s["D30"], s["steady"]], 1)
        sl.append(np.linalg.lstsq(X, s["lnNT"], rcond=None)[0])
    sl = np.array(sl)
    D["per_subject_steady_slope_negative"] = f"{int((sl[:, 1] < 0).sum())}/{len(sl)}"
    D["per_subject_D30_slope_positive"] = f"{int((sl[:, 0] > 0).sum())}/{len(sl)}"
    D["simple_r"] = {k: float(np.mean(np.concatenate([s["lnNT"] * s[k] for s in S]))) for k in ("D30", "steady", "fast", "power")}
    return D


if __name__ == "__main__":
    R = {"pig": check(sys.argv[1]), "hmc": check(sys.argv[2])}
    with open(sys.argv[3], "w") as fh:
        json.dump(R, fh, indent=1)
    print(json.dumps(R, indent=1))
