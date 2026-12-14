"""Study TC: the two currencies of time inside single brains (pre-registered).

Pre-registration: docs/research/TIME_CURRENCIES_PREREG.md. Fresh data: DANDI:000939 (mouse
postsubiculum, wake/NREM) and DANDI:000166 (mouse V1, wake/NREM/REM), streamed from S3.

    python -m nprime.time_currencies fetch {000939|000166} CACHE
    python -m nprime.time_currencies one PATH OUT          (one session -> OUT/<name>.json)
    python -m nprime.time_currencies run CACHE OUT [workers]
    python -m nprime.time_currencies score OUT RESULT.json
"""
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
import zlib

import numpy as np

DANDI = "https://dandiarchive.s3.amazonaws.com/"
LABELS = {"wake": "wake", "awake": "wake", "nrem": "nrem", "non-rem": "nrem", "sws": "nrem",
          "rem": "rem"}


def _dec(s):
    return s.decode() if isinstance(s, bytes) else str(s)


# ----------------------------------------------------------------------------- fetch
def fetch(ds, cache, log=print):
    import h5py
    import remfile
    os.makedirs(cache, exist_ok=True)
    with urllib.request.urlopen(DANDI + f"dandisets/{ds}/draft/assets.jsonld") as r:
        assets = json.load(r)
    for x in sorted(assets, key=lambda x: x["path"]):
        if not x["path"].endswith(".nwb"):
            continue
        name = ds + "_" + x["path"].split("/")[-1].replace(".nwb", "")
        p = os.path.join(cache, name + ".npz")
        if os.path.exists(p) or os.path.exists(p + ".none"):
            continue
        url = [u for u in x["contentUrl"] if "s3" in u][0]
        try:
            f = h5py.File(remfile.File(url, verbose=False), "r")
            if ds == "000939":
                g = f["intervals/sleep_states"]
                lab = [_dec(s) for s in g["state"][:]]
                area_name = "PoSub"
            else:
                g = f["processing/Neural states/Sleep states"]
                lab = [_dec(s) for s in g["label"][:]]
                area_name = None
            lab = np.array([LABELS.get(s.strip().lower(), s.strip().lower()) for s in lab])
            u = f["units"]
            si = u["spike_times_index"][:]
            st = u["spike_times"][:]
            starts = np.r_[0, si[:-1]]
            if area_name is None and "brain_region" in u:
                area = np.array([_dec(s) for s in u["brain_region"][:]])
            elif area_name is None:
                area = np.array(["VISp"] * len(si))  # amendment A1: 000166 is V1 only
            else:
                area = np.array([area_name] * len(si))
            np.savez_compressed(p, area=area, n_units=len(si), st_label=lab,
                                st_start=g["start_time"][:].astype(float),
                                st_stop=g["stop_time"][:].astype(float),
                                **{f"s_{i}": st[starts[i]:si[i]] for i in range(len(si))})
            log(f"[TC] {name}: {len(si)} units, states {sorted(set(lab))}")
        except Exception as ex:  # noqa: BLE001
            log(f"[TC] {name}: failed {ex!r}")
            open(p + ".none", "w").close()


# ----------------------------------------------------------------------------- drift index
def drift_index(S, units, st, rng, win=300.0, blk=30.0, k=5, nshuf=20, W=None):
    """D30: share of top-k PC variance (1 s bins) carried by 30 s block means in 300 s windows,
    minus the same share after the 1 s bins are shuffled within the window (mean of nshuf)."""
    nb, per = int(win / blk), int(blk)
    Xs = _windows(S, units, st, win, nb * per)
    if not Xs or W is None:
        return float("nan"), 0, W
    Wk, mu = W
    vals = []
    for x in Xs:
        y = Wk.T @ (x - mu[:, None])
        v = y.var(1).sum()
        if v <= 0:
            continue
        real = y.reshape(k, nb, per).mean(2).var(1).sum() / v
        null = []
        for _ in range(nshuf):
            ys = y[:, rng.permutation(nb * per)]
            null.append(ys.reshape(k, nb, per).mean(2).var(1).sum() / v)
        vals.append(real - float(np.mean(null)))
    return (float(np.mean(vals)) if vals else float("nan")), len(vals), W


def _windows(S, units, st, win=300.0, nbins=300):
    from .sleep_time import B
    f = int(round(1.0 / B))
    out = []
    for s, e in S.state_bouts(st):
        t = s
        while t + win <= e:
            x = S.counts(units, t, t + win)
            n = (x.shape[1] // f) * f
            out.append(np.sqrt(x[:, :n].reshape(x.shape[0], -1, f).sum(2).astype(float))[:, :nbins])
            t += win
    return out


def pooled_basis(S, units, states, k=5):
    Xs = [x for st in states for x in _windows(S, units, st)]
    if not Xs:
        return None
    P = np.concatenate(Xs, 1)
    mu = P.mean(1)
    U, _, _ = np.linalg.svd(P - mu[:, None], full_matrices=False)
    return (U[:, :k], mu)


# ----------------------------------------------------------------------------- one session
def one(path, out):
    from .sleep_time import SleepSession, select_units, time_count_sleep
    from .time_dissipation import bout_segments_sleep, irrev_states
    rng = np.random.default_rng(zlib.crc32(os.path.basename(path).encode()))
    S = SleepSession(path)
    good = select_units(S)[0]
    r = dict(session=S.name, n_units=len(good))
    if len(good) >= 20:
        tc = time_count_sleep(S, good, rng, nperm=20)
        if tc is not None:
            segs = {st: bout_segments_sleep(S, good, st) for st in tc}
            r["time"] = tc
            r["states"] = irrev_states({k: v for k, v in segs.items() if v}, rng)
            # one PCA basis per session, fitted on the 300 s windows of all states pooled
            W = pooled_basis(S, good, list(tc))
            r["drift"] = {}
            for st in tc:
                d, n, _ = drift_index(S, good, st, rng, W=W)
                r["drift"][st] = dict(D30=d, windows=n)
    with open(os.path.join(out, S.name + ".json"), "w") as fh:
        json.dump(r, fh)
    return r


def run(cache, out, workers=4):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    paths = sorted(os.path.join(cache, p) for p in os.listdir(cache) if p.endswith(".npz"))
    todo = [p for p in paths if not os.path.exists(os.path.join(out, os.path.basename(p)[:-4] + ".json"))]
    running = []
    while todo or running:
        while todo and len(running) < workers:
            p = todo.pop(0)
            running.append(subprocess.Popen([sys.executable, "-m", "nprime.time_currencies", "one", p, out], env=env))
        time.sleep(1)
        running = [pr for pr in running if pr.poll() is None]


# ----------------------------------------------------------------------------- score
def _binom_p(k, n):
    """one-sided P(X >= k), X ~ Bin(n, 1/2)."""
    from scipy.stats import binom
    return float(binom.sf(k - 1, n, 0.5)) if n else float("nan")


def pairs_for(rows):
    out = []
    for r in rows:
        if "time" not in r:
            continue
        sts = [s for s in ("wake", "nrem", "rem") if s in r["time"] and s in r.get("states", {})]
        for i in range(len(sts)):
            for j in range(i + 1, len(sts)):
                a, b = sts[i], sts[j]
                def g(st):
                    return dict(lnNT=r["time"][st]["lnNT"],
                                irr=r["states"][st].get("E1cv_k5_t0.25", float("nan")),
                                D30=r.get("drift", {}).get(st, {}).get("D30", float("nan")),
                                rate=r["states"][st].get("rate", float("nan")))
                A, Bv = g(a), g(b)
                out.append(dict(session=r["session"], a=a, b=b,
                                **{f"d_{k}": A[k] - Bv[k] for k in A}))
    return out


def score(out, result):
    rows = [json.load(open(os.path.join(out, p))) for p in sorted(os.listdir(out)) if p.endswith(".json")]
    R = {"prereg": "docs/research/TIME_CURRENCIES_PREREG.md", "datasets": {}}
    for ds in ("000939", "000166"):
        rs = [r for r in rows if r["session"].startswith(ds)]
        P = pairs_for(rs)
        D = {"sessions": len(rs), "sessions_used": sum("time" in r for r in rs), "pairs": len(P)}

        def share(key, sign):
            v = [p for p in P if np.isfinite(p["d_lnNT"]) and np.isfinite(p[key]) and p[key] != 0 and p["d_lnNT"] != 0]
            k = sum((np.sign(p["d_lnNT"]) == np.sign(p[key])) == (sign > 0) for p in v)
            return k, len(v)
        k, n = share("d_irr", -1); D["H1"] = dict(opposite=k, n=n, p=_binom_p(k, n), pass_=bool(n and _binom_p(k, n) < 0.05))
        k, n = share("d_D30", +1); D["H2"] = dict(same=k, n=n, share=k / n if n else None, p=_binom_p(k, n),
                                                  pass_=bool(n and k / n >= 0.65 and _binom_p(k, n) < 0.05))
        k, n = share("d_rate", +1); D["H4"] = dict(same=k, n=n, p=_binom_p(k, n), pass_=bool(n and _binom_p(k, n) < 0.05))
        # H3: rank regression with session bootstrap
        v = [p for p in P if all(np.isfinite(p[x]) for x in ("d_lnNT", "d_D30", "d_irr"))]
        if len(v) >= 6:
            from scipy.stats import rankdata
            sess = sorted(set(p["session"] for p in v))

            def coef(vv):
                y = rankdata([p["d_lnNT"] for p in vv]); x1 = rankdata([p["d_D30"] for p in vv]); x2 = rankdata([p["d_irr"] for p in vv])
                Z = np.c_[np.ones(len(vv)), (x1 - x1.mean()) / (x1.std() or 1), (x2 - x2.mean()) / (x2.std() or 1)]
                y = (y - y.mean()) / (y.std() or 1)
                b = np.linalg.lstsq(Z, y, rcond=None)[0]
                return b[1], b[2]
            b1, b2 = coef(v)
            rng = np.random.default_rng(1)
            boots = []
            for _ in range(2000):
                pick = rng.choice(sess, len(sess), replace=True)
                vv = [p for s in pick for p in v if p["session"] == s]
                if len(vv) >= 4:
                    boots.append(coef(vv))
            bt = np.array(boots)
            lo2, hi2 = np.percentile(bt[:, 1], [2.5, 97.5])
            lo1, hi1 = np.percentile(bt[:, 0], [2.5, 97.5])
            D["H3"] = dict(n=len(v), b_D30=float(b1), ci_D30=[float(lo1), float(hi1)], b_irr=float(b2),
                           ci_irr=[float(lo2), float(hi2)], pass_=bool(hi2 < 0.10), contradict=bool(lo2 > 0))
        else:
            D["H3"] = dict(n=len(v), pass_=False, contradict=False, note="too few pairs")
        D["pairs_detail"] = P
        R["datasets"][ds] = D
    d = R["datasets"]
    h3 = [d[x]["H3"]["pass_"] for x in d]
    h2 = [d[x]["H2"]["pass_"] for x in d]
    if any(d[x]["H3"].get("contradict") for x in d):
        R["verdict"] = "contradicted"
    elif all(h3) and any(h2):
        R["verdict"] = "supported"
    else:
        R["verdict"] = "inconclusive"
    with open(result, "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return R



# ----------------------------------------------------------------------------- TC2: within-state windows
def tc2_session(path, out):
    from .sleep_time import B, SleepSession, decode_mi, select_units
    from .time_dissipation import gauss_irrev, project
    rng = np.random.default_rng(zlib.crc32(("tc2" + os.path.basename(path)).encode()))
    S = SleepSession(path)
    good = select_units(S)[0]
    r = dict(session=S.name, n_units=len(good), cells={})
    if len(good) < 20:
        return r
    wins = {st: [] for st in ("wake", "nrem")}
    for st in wins:
        for s, e in S.state_bouts(st):
            t = s
            while t + 300.0 <= e:
                wins[st].append((t, t + 300.0))
                t += 300.0
    allw = [w for st in wins for w in wins[st]]
    if not allw:
        return r
    X50 = {w: S.counts(good, w[0], w[1])[:, :6000] for w in allw}
    _, W25 = project([X50[w] for w in allw], 5, 0.25)
    Wd = pooled_basis(S, good, list(wins))
    for st, ws in wins.items():
        rows = []
        for w in ws:
            x = X50[w]
            lnNT = float(np.mean([decode_mi(x[:, i * 1200:(i + 1) * 1200], 12, rng, 20)[0] for i in range(5)]))
            P, _ = project([x], 5, 0.25, W25)
            irr = gauss_irrev(P, 1)["cv"]
            # D30 of this window
            f = int(round(1.0 / B))
            y1 = np.sqrt(x[:, :6000].reshape(x.shape[0], -1, f).sum(2).astype(float))[:, :300]
            Wk, mu = Wd
            y = Wk.T @ (y1 - mu[:, None])
            v = y.var(1).sum()
            if v > 0:
                real = y.reshape(5, 10, 30).mean(2).var(1).sum() / v
                null = np.mean([y[:, rng.permutation(300)].reshape(5, 10, 30).mean(2).var(1).sum() / v for _ in range(20)])
                d30 = float(real - null)
            else:
                d30 = float("nan")
            rows.append(dict(t0=w[0], lnNT=lnNT, D30=d30, irr=float(irr), rate=float(x.sum() / (x.size * B))))
        r["cells"][st] = rows
    with open(os.path.join(out, S.name + ".json"), "w") as fh:
        json.dump(r, fh)
    return r


def tc2_run(cache, out, workers=4):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    paths = sorted(os.path.join(cache, p) for p in os.listdir(cache) if p.endswith(".npz"))
    todo = [p for p in paths if not os.path.exists(os.path.join(out, os.path.basename(p)[:-4] + ".json"))]
    running = []
    while todo or running:
        while todo and len(running) < workers:
            p = todo.pop(0)
            running.append(subprocess.Popen([sys.executable, "-m", "nprime.time_currencies", "tc2one", p, out], env=env))
        time.sleep(1)
        running = [pr for pr in running if pr.poll() is None]


def tc2_score(out, result, min_windows=8):
    from scipy.stats import rankdata
    rows = [json.load(open(os.path.join(out, p))) for p in sorted(os.listdir(out)) if p.endswith(".json")]
    R = {"registration": "TC2 in docs/research/TIME_CURRENCIES_PREREG.md", "datasets": {}}

    def z(a):
        a = rankdata(a)
        return (a - a.mean()) / (a.std() or 1)
    for ds in ("000939", "000166"):
        cells = []
        for r in rows:
            if not r["session"].startswith(ds):
                continue
            for st, ws in r.get("cells", {}).items():
                ws = [w for w in ws if all(np.isfinite(w[k]) for k in ("lnNT", "D30", "irr"))]
                if len(ws) >= min_windows:
                    cells.append(dict(session=r["session"], state=st, n=len(ws),
                                      y=z([w["lnNT"] for w in ws]), d=z([w["D30"] for w in ws]),
                                      i=z([w["irr"] for w in ws]), rt=z([w["rate"] for w in ws])))

        def fit(cs):
            y = np.concatenate([c["y"] for c in cs]); d = np.concatenate([c["d"] for c in cs]); i = np.concatenate([c["i"] for c in cs])
            Z = np.c_[d, i]
            return np.linalg.lstsq(Z, y, rcond=None)[0]
        D = dict(cells=len(cells), windows=int(sum(c["n"] for c in cells)),
                 cells_by_state={st: sum(c["state"] == st for c in cells) for st in ("wake", "nrem")})
        if len(cells) >= 3:
            b = fit(cells)
            sess = sorted(set(c["session"] for c in cells))
            rng = np.random.default_rng(2)
            bt = []
            for _ in range(2000):
                pick = rng.choice(sess, len(sess), replace=True)
                cs = [c for s in pick for c in cells if c["session"] == s]
                bt.append(fit(cs))
            bt = np.array(bt)
            ci_d = np.percentile(bt[:, 0], [2.5, 97.5]).tolist(); ci_i = np.percentile(bt[:, 1], [2.5, 97.5]).tolist()
            D.update(b_D30=float(b[0]), ci_D30=ci_d, b_irr=float(b[1]), ci_irr=ci_i,
                     H5_pass=bool(ci_i[1] < 0.10), H6_pass=bool(ci_d[0] > 0), contradict=bool(ci_i[0] > 0))
            # descriptive (not registered): simple within-cell correlations
            D["mean_r_lnNT_irr"] = float(np.mean([np.mean(c["y"] * c["i"]) for c in cells]))
            D["mean_r_lnNT_D30"] = float(np.mean([np.mean(c["y"] * c["d"]) for c in cells]))
            D["mean_r_lnNT_rate"] = float(np.mean([np.mean(c["y"] * c["rt"]) for c in cells]))
            D["mean_r_D30_irr"] = float(np.mean([np.mean(c["d"] * c["i"]) for c in cells]))
            for st in ("wake", "nrem"):
                cs = [c for c in cells if c["state"] == st]
                if len(cs) >= 3:
                    bb = fit(cs)
                    D[f"by_state_{st}"] = dict(cells=len(cs), b_D30=float(bb[0]), b_irr=float(bb[1]))
        else:
            D.update(H5_pass=False, H6_pass=False, contradict=False, note="too few cells")
        R["datasets"][ds] = D
    d = R["datasets"]
    if any(d[x].get("contradict") for x in d):
        R["verdict"] = "contradicted"
    elif all(d[x].get("H5_pass") for x in d):
        R["verdict"] = "supported"
    else:
        R["verdict"] = "inconclusive"
    with open(result, "w") as fh:
        json.dump(R, fh, indent=1)
    return R


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fetch":
        fetch(a[1], a[2])
    elif a[0] == "one":
        one(a[1], a[2])
    elif a[0] == "run":
        run(a[1], a[2], int(a[3]) if len(a) > 3 else 4)
    elif a[0] == "score":
        R = score(a[1], a[2])
        print(json.dumps({k: {h: {kk: vv for kk, vv in v[h].items()} for h in ("H1", "H2", "H3", "H4")}
                          for k, v in R["datasets"].items()}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), R["verdict"])
    elif a[0] == "tc2one":
        tc2_session(a[1], a[2])
    elif a[0] == "tc2run":
        tc2_run(a[1], a[2], int(a[3]) if len(a) > 3 else 4)
    elif a[0] == "tc2score":
        R = tc2_score(a[1], a[2])
        print(json.dumps(R, indent=1))
