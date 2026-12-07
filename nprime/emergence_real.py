"""Emergence onset rule against real data (``nprime emergence-real``).

Tests the rule from the emergence study (docs/research/EMERGENCE.md),

    continuous emergence:     N* ~ C * eps^-(2*beta + gamma), start forgotten
    discontinuous emergence:  a critical seed share rho*, independent of N

on public recordings. Nothing here is committed as data: every dataset is fetched into a cache
directory on demand and only small summary numbers are written out.

Datasets
--------
* Fireflies: Photinus carolinus in a tent, N = 1, 5, 10, 15, 20 (Sarfati, Joshi, Martin, Hayes,
  Iyer-Biswas, Peleg, eLife 12:e78908, 2023). Inter-burst intervals from
  github.com/owingit/emergent_periodicity (experimental_data/experimental/ibsNNff.csv) and the
  single-firefly inter-flash distribution envelope_01ff.csv.
* Neurons: mouse retrosplenial cortex, 14 sessions, 31-71 units each, wake exploration and
  slow-wave sleep in the same neurons (DANDI:000987, Peyrache lab; Skromne Carrasco et al.,
  Curr. Biol. 2024). Read from the public DANDI S3 bucket.
* Adoption: committed-minority tipping experiment (Centola, Becker, Brackbill, Baronchelli,
  Science 360:1116, 2018), numbers as published (raw data: Harvard Dataverse doi:10.7910/DVN/11HUAG).
* Power grids: published scaling of frequency noise with grid size (Rydin Gorjao et al.,
  Nat. Commun. 11:6362, 2020). Raw series are on OSF/Zenodo; ``grid_stats`` reads them if present.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import urllib.request

import numpy as np

FIREFLY_REPO = "https://github.com/owingit/emergent_periodicity"
FIREFLY_N = (1, 5, 10, 15, 20)
DANDI_BUCKET = "https://dandiarchive.s3.amazonaws.com/"
RSC_SET, RSC_VERSION = "000987", "0.261003.2342"


# --------------------------------------------------------------------------- fetching


def fetch_fireflies(cache: str) -> str:
    d = os.path.join(cache, "emergent_periodicity")
    if not os.path.isdir(d):
        os.makedirs(cache, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", FIREFLY_REPO, d], check=True)
    return d


def fetch_rsc(cache: str, limit: int | None = None) -> list[str]:
    d = os.path.join(cache, "dandi_" + RSC_SET)
    os.makedirs(d, exist_ok=True)
    url = f"{DANDI_BUCKET}dandisets/{RSC_SET}/{RSC_VERSION}/assets.jsonld"
    assets = json.loads(urllib.request.urlopen(url, timeout=60).read())
    out = []
    for a in assets[:limit]:
        src = next(u for u in a["contentUrl"] if "s3" in u)
        fn = os.path.join(d, os.path.basename(a["path"]))
        if not os.path.exists(fn) or os.path.getsize(fn) != a["contentSize"]:
            urllib.request.urlretrieve(src, fn)
        out.append(fn)
    return sorted(out)


# --------------------------------------------------------------------------- fireflies


def _spread(x):
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    return {"n_intervals": int(len(x)), "mean": float(x.mean()), "sd": float(x.std()),
            "median": float(q50), "iqr": float(q75 - q25), "rel_width": float((q75 - q25) / q50)}


def min_of_n(t, p, n):
    """Distribution of the earliest of n independent single-firefly intervals (the
    'fastest flasher sets the beat' baseline; Sarfati et al. 2023)."""
    F = np.cumsum(p) / p.sum()
    Fm = 1 - (1 - F) ** n
    pm = np.diff(np.r_[0, Fm])
    m = float((t * pm).sum())
    q = [float(t[min(np.searchsorted(Fm, a), len(t) - 1)]) for a in (0.25, 0.5, 0.75)]
    return {"mean": m, "sd": float(np.sqrt(((t - m) ** 2 * pm).sum())), "median": q[1],
            "q25": q[0], "q75": q[2], "iqr": q[2] - q[0], "rel_width": (q[2] - q[0]) / q[1]}


def _slope(Ns, ys):
    return float(np.polyfit(np.log(Ns), np.log(ys), 1)[0])


def fireflies(intervals: dict, envelope=None, boot=2000, seed=1):
    """intervals: {N: array of collective inter-burst intervals in s}."""
    rng = np.random.default_rng(seed)
    Ns = sorted(intervals)
    big = [n for n in Ns if n > 1]
    per = {str(n): _spread(np.asarray(intervals[n])) for n in Ns}
    fits = {}
    for key in ("iqr", "rel_width", "sd"):
        ys = [per[str(n)][key] for n in big]
        bs = []
        for _ in range(boot):
            yb = [_spread(rng.choice(intervals[n], len(intervals[n])))[key] for n in big]
            bs.append(_slope(big, yb))
        fits[key] = {"slope": _slope(big, ys), "ci95": [float(v) for v in np.percentile(bs, [2.5, 97.5])]}
    # sharpness jump: how much narrower per doubling between 10 and 20
    out = {"per_N": per, "fits_N5_to_20": fits, "mean_field_slope": -0.5}
    if envelope is not None:
        t, p = envelope
        mn = {str(n): min_of_n(t, p, n) for n in Ns}
        out["min_of_N"] = mn
        out["min_of_N_slope"] = {k: _slope(big, [mn[str(n)][k] for n in big]) for k in ("iqr", "rel_width", "sd")}
        out["data_over_min_of_N_iqr"] = {str(n): per[str(n)]["iqr"] / mn[str(n)]["iqr"] for n in big}
    # onset: first N whose relative width is below 0.5 (half the median)
    out["onset_N_relwidth_below_half"] = next((n for n in Ns if per[str(n)]["rel_width"] < 0.5), None)
    return out


def load_fireflies(d):
    base = os.path.join(d, "experimental_data", "experimental")
    iv = {}
    for n in FIREFLY_N:
        x = np.loadtxt(os.path.join(base, f"ibs{n:02d}ff.csv"))
        iv[n] = x[x > 0]
    e = np.loadtxt(os.path.join(base, "envelope_01ff.csv"), delimiter=",")
    return iv, (e[:, 0], e[:, 1])


# --------------------------------------------------------------------------- neurons


def bin_counts(trains, intervals, dt):
    mats = []
    for a, b in intervals:
        if b - a < 5 * dt:
            continue
        edges = np.arange(a, b, dt)
        mats.append(np.array([np.histogram(tr, edges)[0] for tr in trains]))
    return np.concatenate(mats, axis=1).astype(float)


def mean_corr(X):
    """Variance-weighted mean pairwise correlation rho = mean covariance / mean variance."""
    C = np.cov(X)
    v = np.diag(C)
    n = len(v)
    return float((C.sum() - v.sum()) / (n * (n - 1)) / v.mean())


def chi_curve(X, Ns, rng, reps=40):
    """Golomb synchrony chi(N) = sqrt(Var(pop mean) / mean(Var(single))) over random subsets."""
    out = []
    for N in Ns:
        vals = []
        for _ in range(reps):
            Y = X[rng.choice(len(X), N, replace=False)]
            vals.append(Y.mean(0).var() / Y.var(1).mean())
        out.append(float(np.sqrt(np.mean(vals))))
    return out


def twin_neurons(Xa, Xb, factor):
    """Observer twin test between an ordered state (a) and a disordered state (b).
    Mean-field form chi^2(N) = rho + (1 - rho)/N gives the ratio and its ceiling."""
    ra, rb = mean_corr(Xa), mean_corr(Xb)
    ceiling = float(np.sqrt(ra / max(rb, 1e-12)))
    f2 = factor * factor
    nstar = float((f2 - 1) / (ra - f2 * rb)) if ra > f2 * rb else None
    return {"rho_ordered": ra, "rho_disordered": rb, "ratio_ceiling": ceiling, f"Nstar_{factor}x": nstar}


def bimodality(pop):
    from scipy.stats import kurtosis, skew
    return float((skew(pop) ** 2 + 1) / (kurtosis(pop) + 3))


def neuron_session(path, dts=(0.02, 0.05, 0.1), rng=None, min_rate=0.1):
    import h5py
    rng = rng or np.random.default_rng(7)
    with h5py.File(path, "r") as h:
        idx = h["units/spike_times_index"][:]
        trains = np.split(h["units/spike_times"][:], idx[:-1])
        ep = h["intervals/epochs"]
        tags = [t.decode() for t in ep["tags"][:]]
        wake = [(a, b) for a, b, t in zip(ep["start_time"][:], ep["stop_time"][:], tags) if t == "wake"]
        sws = list(zip(h["intervals/SWS/start_time"][:], h["intervals/SWS/stop_time"][:]))
    res = {"session": os.path.basename(path).split("_behavior")[0], "units": len(trains),
           "wake_s": float(sum(b - a for a, b in wake)), "sws_s": float(sum(b - a for a, b in sws))}
    for dt in dts:
        W, S = bin_counts(trains, wake, dt), bin_counts(trains, sws, dt)
        keep = (W.mean(1) / dt > min_rate) & (S.mean(1) / dt > min_rate)
        W, S = W[keep], S[keep]
        n = int(keep.sum())
        Ns = sorted({k for k in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64) if k < n} | {n})
        cw, cs = chi_curve(W, Ns, rng), chi_curve(S, Ns, rng)
        r = {"n": n, "Ns": Ns, "chi_wake": cw, "chi_sws": cs,
             "ratio": [a / b for a, b in zip(cs, cw)],
             "bimodality_wake": bimodality(W.sum(0)), "bimodality_sws": bimodality(S.sum(0))}
        for fac in (2, 4):
            r.update(twin_neurons(S, W, fac))
        r["Nstar_2x_observed"] = next((N for N, q in zip(Ns, r["ratio"]) if q >= 2), None)
        res[f"dt{int(round(dt * 1000))}ms"] = r
    return res


def neurons_summary(sessions, dt_key="dt50ms"):
    rows = [s[dt_key] for s in sessions]
    rw = np.array([r["rho_disordered"] for r in rows])
    rs = np.array([r["rho_ordered"] for r in rows])
    ceil = np.array([r["ratio_ceiling"] for r in rows])
    n2 = [r["Nstar_2x"] for r in rows]
    n4 = [r["Nstar_4x"] for r in rows]
    fin2 = [v for v in n2 if v is not None]
    return {
        "bin": dt_key, "sessions": len(rows),
        "rho_wake_median": float(np.median(rw)), "rho_wake_range": [float(rw.min()), float(rw.max())],
        "rho_sws_median": float(np.median(rs)), "rho_sws_range": [float(rs.min()), float(rs.max())],
        "sws_over_wake_rho_median": float(np.median(rs / rw)),
        "ratio_ceiling_range": [float(ceil.min()), float(ceil.max())],
        "sessions_2x_reachable": len(fin2), "Nstar_2x_range": [min(fin2), max(fin2)] if fin2 else None,
        "Nstar_2x_median": float(np.median(fin2)) if fin2 else None,
        "sessions_4x_reachable": sum(v is not None for v in n4),
        "sessions_2x_within_recorded": sum(r["Nstar_2x_observed"] is not None for r in rows),
        "recorded_units_range": [min(r["n"] for r in rows), max(r["n"] for r in rows)],
        "bimodality_sws_gt_wake": int(sum(r["bimodality_sws"] > r["bimodality_wake"] for r in rows)),
        "bimodality_sws_max": float(max(r["bimodality_sws"] for r in rows)),
    }


# --------------------------------------------------------------------------- adoption and grids (published numbers)

ADOPTION = {
    "source": "Centola, Becker, Brackbill, Baronchelli, Science 360:1116 (2018)",
    "groups": 10, "group_size_range": [20, 30], "participants": 194,
    "largest_failed_share": 0.21, "smallest_successful_share": 0.25,
    "adoption_below_25pct": 0.06, "adoption_25_to_27pct": [0.72, 1.00],
    "model_N_range_without_effect": [20, 100000], "model_memory": 12,
    "simulation_reference": "our Watts runs: 0.7% / 2.2% / 3.2% at z = 8 / 11 / 14, N = 1e3 to 1e6",
}

GRIDS = {
    "source": "Rydin Gorjao et al., Nat. Commun. 11:6362 (2020)",
    "finding": "frequency-noise amplitude falls roughly as N^-1/2 (N = population served) over about "
               "four orders of magnitude, then saturates for the largest grids; exceptions (South "
               "Africa, Iceland) attributed to local control or non-Gaussian noise",
    "raw_data": "OSF project m43tg; Zenodo 3744121 (Continental Europe, Great Britain, Nordic)",
}


def grid_stats(csv_paths):
    """Standard deviation and kurtosis of frequency from CSVs of (time, Hz). For local runs."""
    from scipy.stats import kurtosis
    out = {}
    for p in csv_paths:
        f = np.genfromtxt(p, delimiter=",", usecols=1, skip_header=1)
        f = f[np.isfinite(f)]
        out[os.path.basename(p)] = {"sd_mHz": float(1e3 * f.std()), "kurtosis": float(kurtosis(f) + 3)}
    return out


# --------------------------------------------------------------------------- driver


def run(cache: str, n_rsc: int | None = None):
    d = fetch_fireflies(cache)
    iv, env = load_fireflies(d)
    ff = fireflies(iv, env)
    files = fetch_rsc(cache, n_rsc)
    rng = np.random.default_rng(7)
    sess = [neuron_session(p, rng=rng) for p in files]
    res = {"fireflies": ff, "neurons": {"sessions": sess,
                                         "summary": {k: neurons_summary(sess, k) for k in ("dt20ms", "dt50ms", "dt100ms")}},
           "adoption": ADOPTION, "grids": GRIDS}
    res["firefly_intervals"] = {str(n): [round(float(v), 3) for v in iv[n]] for n in iv}
    return res
