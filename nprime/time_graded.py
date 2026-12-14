"""Study TG: which entropy pays for time, on graded brain states (pre-registered).

Pre-registration: docs/research/TIME_GRADED_PREREG.md. Fresh data:
  * OpenNeuro ds003380: juvenile pigs, ECoG + thalamic EThG, graded sedation (isoflurane,
    fentanyl, propofol burst suppression, moderate propofol), gradual ischemia and recovery,
    about 300 s per state, 2000 Hz.
  * PhysioNet HMC sleep staging (hmc-sleep-staging 1.0.0): human PSG, 4 EEG derivations at
    256 Hz, AASM stages W, N1, N2, N3, R; all 154 records.

    python -m nprime.time_graded fetch {pig|hmc} CACHE
    python -m nprime.time_graded one {pig|hmc} PATH OUT     (one subject -> OUT/<name>.json)
    python -m nprime.time_graded run {pig|hmc} CACHE OUT [workers]
    python -m nprime.time_graded score OUTPIG OUTHMC RESULT.json
"""
import io
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
import zlib

import numpy as np

ON = "https://s3.amazonaws.com/openneuro.org/ds003380/"
HMC = "https://physionet-open.s3.amazonaws.com/hmc-sleep-staging/1.0.0/"
PIG_CH = list(range(5, 16))            # channels 6-16: nine ECoG + RTN + LD (0-based 5..15)
HMC_CH = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2"]
HMC_STAGE = {"Sleep stage W": "W", "Sleep stage N1": "N1", "Sleep stage N2": "N2",
             "Sleep stage N3": "N3", "Sleep stage R": "R"}
WIN = 300.0                             # analysis window (s)
FS = 128.0                              # working sampling rate (Hz)
NMAX_STAGE = 6                          # HMC: at most 6 windows per stage per subject
N_HMC = 154
SEED = 20261214


# ----------------------------------------------------------------------------- EDF
def read_edf_bytes(buf, idx=None, labels=None):
    h = buf[:256]
    nh = int(h[184:192])
    ns = int(h[252:256])
    nrec = int(h[236:244])
    dur = float(h[244:252])
    hh = buf[256:nh]
    fld = lambda off, w: [hh[off + i * w: off + (i + 1) * w].decode(errors="ignore").strip() for i in range(ns)]
    lab = fld(0, 16)
    o = ns * (16 + 80 + 8)
    pmin = [float(x) for x in fld(o, 8)]; o += ns * 8
    pmax = [float(x) for x in fld(o, 8)]; o += ns * 8
    dmin = [float(x) for x in fld(o, 8)]; o += ns * 8
    dmax = [float(x) for x in fld(o, 8)]; o += ns * 8 + ns * 80
    nsr = [int(x) for x in fld(o, 8)]
    raw = np.frombuffer(buf[nh:], dtype="<i2")
    rec = sum(nsr)
    nrec = min(nrec, raw.size // rec)
    raw = raw[: nrec * rec].reshape(nrec, rec)
    off = np.r_[0, np.cumsum(nsr)]
    if labels is not None:
        idx = [lab.index(l) for l in labels]
    out = []
    for i in idx:
        d = raw[:, off[i]:off[i + 1]].ravel().astype(float)
        g = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        out.append((d - dmin[i]) * g + pmin[i])
    return np.vstack(out), nsr[idx[0]] / dur


def resample(X, fs):
    from scipy.signal import resample_poly
    from fractions import Fraction
    fr = Fraction(FS / fs).limit_denominator(1000)
    return resample_poly(X, fr.numerator, fr.denominator, axis=1).astype(np.float32)


# ----------------------------------------------------------------------------- fetch
def fetch(kind, cache, log=print):
    os.makedirs(cache, exist_ok=True)
    if kind == "pig":
        part = urllib.request.urlopen(ON + "participants.tsv").read().decode().splitlines()[1:]
        for line in part:
            sub, animal, group = line.split("\t")[:3]
            if sub == "sub-12":                          # README: ignore (BIDS filler)
                continue
            p = os.path.join(cache, f"pig_{sub}.npz")
            if os.path.exists(p):
                continue
            buf = urllib.request.urlopen(ON + f"{sub}/eeg/{sub}_edf.tar.gz").read()
            arr = {}
            with tarfile.open(fileobj=io.BytesIO(buf)) as tf:
                for m in tf.getmembers():
                    if not m.name.endswith(".edf"):
                        continue
                    st = m.name.split("_state")[-1][:-4]
                    X, fs = read_edf_bytes(tf.extractfile(m).read(), idx=PIG_CH)
                    arr[f"state_{st}"] = resample(X, fs)
                    arr[f"name_{st}"] = np.array(os.path.basename(m.name))
            np.savez_compressed(p, group=group, animal=animal, **arr)
            log(f"[TG] pig {sub} {animal} {group}: states {sorted(k[6:] for k in arr if k.startswith('state_'))}")
    elif kind == "hmc":
        recs = urllib.request.urlopen(HMC + "RECORDS").read().decode().split()[:N_HMC]
        for r in recs:
            name = os.path.basename(r).replace(".edf", "")
            p = os.path.join(cache, f"hmc_{name}.npz")
            if os.path.exists(p):
                continue
            buf = urllib.request.urlopen(HMC + f"recordings/{name}.edf").read()
            X, fs = read_edf_bytes(buf, labels=HMC_CH)
            txt = urllib.request.urlopen(HMC + f"recordings/{name}_sleepscoring.txt").read().decode()
            on, stg = [], []
            for line in txt.splitlines()[1:]:
                c = [x.strip() for x in line.split(",")]
                if len(c) >= 5 and c[4] in HMC_STAGE and float(c[3]) == 30:
                    on.append(float(c[2])); stg.append(HMC_STAGE[c[4]])
            np.savez_compressed(p, X=resample(X, fs), onset=np.array(on), stage=np.array(stg))
            log(f"[TG] hmc {name}: {X.shape[1] / fs / 3600:.1f} h, {len(on)} epochs")


# ----------------------------------------------------------------------------- windows
def windows_pig(z):
    out = []
    for k in sorted(z.files):
        if k.startswith("state_") and not k.endswith("_full"):     # amendment A1
            X = z[k]
            n = int(WIN * FS)
            if X.shape[1] >= n:
                out.append((k[6:], X[:, :n].astype(float)))
    return out


def windows_hmc(z, rng):
    X, on, stg = z["X"], z["onset"], z["stage"]
    runs = {}
    i = 0
    while i < len(stg):
        j = i
        while j + 1 < len(stg) and stg[j + 1] == stg[i] and abs(on[j + 1] - on[j] - 30) < 1e-6:
            j += 1
        a, b = on[i], on[j] + 30
        t = a
        while t + WIN <= b:
            runs.setdefault(stg[i], []).append(t)
            t += WIN
        i = j + 1
    out = []
    n = int(WIN * FS)
    for st in ("W", "N1", "N2", "N3", "R"):
        ts = runs.get(st, [])
        if len(ts) > NMAX_STAGE:
            ts = sorted(rng.choice(ts, NMAX_STAGE, replace=False))
        for t in ts:
            s0 = int(round(t * FS))
            if s0 + n <= X.shape[1]:
                out.append((st, X[:, s0:s0 + n].astype(float)))
    return out


# ----------------------------------------------------------------------------- one subject
def _safe(f):
    try:
        return f()
    except np.linalg.LinAlgError:
        return float("nan")


def analyse(name, wins, rng):
    from .time_dissipation import gauss_irrev
    from .time_dissipation_fresh import decode_mi_feat, eeg_features
    if len(wins) < 4:
        return dict(session=name, skipped="fewer than 4 windows", windows=[])
    feats, bbs, raws = [], [], []
    for st, x in wins:
        x = x - np.median(x, 1, keepdims=True)
        Fe, bb = eeg_features(x, FS)                       # (ch*5) x 600, 0.5 s windows
        feats.append(Fe[:, :600]); bbs.append(bb[:600]); raws.append(x[:, ::2])   # raw at 64 Hz
    # session bases: features (top-5 PCs, all windows pooled) and raw 64 Hz (top-5)
    P = np.concatenate(feats, 1)
    mu = P.mean(1)
    W = np.linalg.svd(P - mu[:, None], full_matrices=False)[0][:, :5]
    R = np.concatenate([r - r.mean(1, keepdims=True) for r in raws], 1)
    Wr = np.linalg.svd(R[:, ::4], full_matrices=False)[0][:, :5]
    rows = []
    for (st, _), Fe, bb, rw in zip(wins, feats, bbs, raws):
        lnNT = float(np.mean([decode_mi_feat(Fe[:, i * 120:(i + 1) * 120], 12, rng, 20)[0] for i in range(5)]))
        y = W.T @ (Fe - mu[:, None])                       # 5 x 600 at 0.5 s
        steady = _safe(lambda: gauss_irrev([y], 1)["cv"])           # amendment A2
        fast = _safe(lambda: gauss_irrev([Wr.T @ (rw - rw.mean(1, keepdims=True))], 1)["cv"])
        y1 = y.reshape(5, 300, 2).mean(2)                  # 1 s bins
        v = y1.var(1).sum()
        if v > 0:
            real = y1.reshape(5, 10, 30).mean(2).var(1).sum() / v
            null = np.mean([y1[:, rng.permutation(300)].reshape(5, 10, 30).mean(2).var(1).sum() / v for _ in range(20)])
            d30 = float(real - null)
        else:
            d30 = float("nan")
        rows.append(dict(state=st, lnNT=lnNT, D30=d30, steady=float(steady), fast=float(fast),
                         power=float(np.log(np.mean(bb)))))
    return dict(session=name, windows=rows)


def one(kind, path, out):
    name = os.path.basename(path)[:-4]
    rng = np.random.default_rng(zlib.crc32(("tg" + name).encode()))
    z = np.load(path)
    wins = windows_pig(z) if kind == "pig" else windows_hmc(z, rng)
    r = analyse(name, wins, rng)
    if kind == "pig":
        r["group"] = str(z["group"]); r["animal"] = str(z["animal"])
    with open(os.path.join(out, name + ".json"), "w") as fh:
        json.dump(r, fh)
    return r


def run(kind, cache, out, workers=4):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    paths = sorted(os.path.join(cache, p) for p in os.listdir(cache) if p.endswith(".npz") and p.startswith(kind))
    todo = [p for p in paths if not os.path.exists(os.path.join(out, os.path.basename(p)[:-4] + ".json"))]
    running = []
    while todo or running:
        while todo and len(running) < workers:
            p = todo.pop(0)
            running.append(subprocess.Popen([sys.executable, "-m", "nprime.time_graded", "one", kind, p, out], env=env))
        time.sleep(1)
        running = [pr for pr in running if pr.poll() is None]


# ----------------------------------------------------------------------------- score
def _z(a):
    from scipy.stats import rankdata
    a = rankdata(a)
    return (a - a.mean()) / (a.std() or 1)


def subjects(out, keys=("lnNT", "D30", "steady", "fast", "power"), states=None):
    S = []
    for p in sorted(os.listdir(out)):
        if not p.endswith(".json"):
            continue
        r = json.load(open(os.path.join(out, p)))
        ws = [w for w in r.get("windows", []) if all(np.isfinite(w[k]) for k in keys)
              and (states is None or w["state"] in states)]
        if len(ws) >= 4:
            S.append(dict(session=r["session"], n=len(ws), states=[w["state"] for w in ws],
                          **{k: _z([w[k] for w in ws]) for k in keys}))
    return S


def fit(S, xs, y="lnNT"):
    Y = np.concatenate([s[y] for s in S])
    Z = np.c_[tuple(np.concatenate([s[x] for s in S]) for x in xs)]
    return np.linalg.lstsq(Z, Y, rcond=None)[0]


def boot(S, xs, nboot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    b = fit(S, xs)
    bt = np.array([fit([S[i] for i in rng.integers(0, len(S), len(S))], xs) for _ in range(nboot)])
    return b, np.percentile(bt, [2.5, 97.5], axis=0).T


def score_set(S):
    D = dict(subjects=len(S), windows=int(sum(s["n"] for s in S)))
    if len(S) < 3:
        D.update(note="too few subjects", G1_pass=False, contradict=False, decidable=False)
        return D
    cat = lambda k: np.concatenate([s[k] for s in S])
    r_guard = float(np.mean(cat("D30") * cat("steady")))
    D["G0_r_D30_steady"] = r_guard
    D["decidable"] = bool(abs(r_guard) <= 0.7)
    b, ci = boot(S, ("D30", "steady"))
    D.update(b_D30=float(b[0]), ci_D30=ci[0].tolist(), b_steady=float(b[1]), ci_steady=ci[1].tolist())
    D["G1_pass"] = bool(D["decidable"] and ci[1][1] < 0.10)
    D["G2_pass"] = bool(ci[0][0] > 0)
    D["contradict"] = bool(ci[1][0] > 0)
    b3, ci3 = boot(S, ("D30", "fast"))
    D.update(b_fast=float(b3[1]), ci_fast=ci3[1].tolist(), G3_pass=bool(ci3[1][1] < 0.10),
             G0_r_D30_fast=float(np.mean(cat("D30") * cat("fast"))))
    b4, ci4 = boot(S, ("D30", "steady", "power"))
    D["G4_energy"] = dict(b_D30=float(b4[0]), b_steady=float(b4[1]), b_power=float(b4[2]),
                          ci_power=ci4[2].tolist(), ci_steady=ci4[1].tolist())
    D["desc_r"] = {k: float(np.mean(cat("lnNT") * cat(k))) for k in ("D30", "steady", "fast", "power")}
    return D


def score(outpig, outhmc, result):
    R = {"registration": "docs/research/TIME_GRADED_PREREG.md", "datasets": {}}
    R["datasets"]["pig"] = score_set(subjects(outpig))
    R["datasets"]["hmc"] = score_set(subjects(outhmc))
    R["secondary"] = {"pig_sedation_only": score_set(subjects(outpig, states={"1", "2", "2.5", "3", "4", "5", "5.5"})),
                      "hmc_sleep_only": score_set(subjects(outhmc, states={"N1", "N2", "N3", "R"}))}
    # state medians (descriptive)
    for nm, out in (("pig", outpig), ("hmc", outhmc)):
        med = {}
        for p in sorted(os.listdir(out)):
            if p.endswith(".json"):
                for w in json.load(open(os.path.join(out, p))).get("windows", []):
                    med.setdefault(w["state"], []).append(w)
        R.setdefault("state_medians", {})[nm] = {st: dict(n=len(v), **{k: float(np.nanmedian([w[k] for w in v]))
                                                  for k in ("lnNT", "D30", "steady", "fast", "power")})
                                                 for st, v in sorted(med.items())}
    d = R["datasets"]
    if any(d[x].get("contradict") for x in d):
        R["verdict"] = "contradicted"
    elif all(d[x].get("G1_pass") for x in d):
        R["verdict"] = "supported"
    elif not any(d[x].get("decidable") for x in d):
        R["verdict"] = "undecidable"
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
        one(a[1], a[2], a[3])
    elif a[0] == "run":
        run(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 4)
    elif a[0] == "score":
        print(json.dumps(score(a[1], a[2], a[3]), indent=1))
