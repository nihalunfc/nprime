"""Study TD fresh data: DANDI:000041 (rat neocortex sleep), Allen Visual Coding Neuropixels
functional-connectivity sessions (spontaneous block, running terciles), OpenNeuro ds005555 (human PSG).

    python -m nprime.time_dissipation_fresh fetch {watson|allen|eeg} CACHE
    python -m nprime.time_dissipation_fresh run {watson|allen|eeg} CACHE OUT
"""
import json
import math
import os
import struct
import sys
import urllib.request
import zlib

import numpy as np

from .time_dissipation import B, TAUS, gauss_irrev, irrev_states, project, run_parallel

DANDI = "https://dandiarchive.s3.amazonaws.com/"
ALLEN = "https://allen-brain-observatory.s3.amazonaws.com/visual-coding-neuropixels/ecephys-cache/"
ON = "https://s3.amazonaws.com/openneuro.org/ds005555/"


# ----------------------------------------------------------------------------- fetch
def fetch_watson(cache, log=print):
    import h5py
    import remfile
    os.makedirs(cache, exist_ok=True)
    with urllib.request.urlopen(DANDI + "dandisets/000041/draft/assets.jsonld") as r:
        a = json.load(r)
    for x in sorted(a, key=lambda x: x["path"]):
        name = "000041_" + x["path"].split("/")[-1].replace(".nwb", "")
        p = os.path.join(cache, name + ".npz")
        if os.path.exists(p) or os.path.exists(p + ".none"):
            continue
        url = [u for u in x["contentUrl"] if "s3" in u][0]
        try:
            f = h5py.File(remfile.File(url, verbose=False), "r")
            u = f["units"]
            g = f["processing/behavior/sleep_states"]
            dec = lambda s: s.decode() if isinstance(s, bytes) else str(s)
            lab = np.array([{"Awake": "wake", "Non-REM": "nrem", "REM": "rem"}.get(dec(s), dec(s)) for s in g["label"][:]])
            si = u["spike_times_index"][:]
            st = u["spike_times"][:]
            starts = np.r_[0, si[:-1]]
            area = np.array([dec(s) for s in u["region"][:]])
            np.savez_compressed(p, area=area, n_units=len(si), st_label=lab,
                                st_start=g["start_time"][:].astype(float), st_stop=g["stop_time"][:].astype(float),
                                **{f"s_{i}": st[starts[i]:si[i]] for i in range(len(si))})
            log(f"[TD] 000041 {name}: {len(si)} units")
        except Exception as ex:
            log(f"[TD] 000041 {name}: failed {ex!r}")
            open(p + ".none", "w").close()


def allen_sessions():
    with urllib.request.urlopen(ALLEN + "sessions.csv") as r:
        lines = r.read().decode().splitlines()
    hdr = lines[0].split(",")
    i, t = hdr.index("id"), hdr.index("session_type")
    return sorted(l.split(",")[i] for l in lines[1:] if l.split(",")[t] == "functional_connectivity")


def fetch_allen(cache, log=print, chunk=8_000_000, shard=0, nshard=1):
    import subprocess
    import h5py
    os.makedirs(cache, exist_ok=True)
    for j_, sid in enumerate(allen_sessions()):
        if j_ % nshard != shard:
            continue
        p = os.path.join(cache, f"allen_{sid}.npz")
        if os.path.exists(p) or os.path.exists(p + ".none"):
            continue
        tmp = os.path.join(cache, f"tmp_{sid}.nwb")
        try:
            subprocess.run(["curl", "-s", "--retry", "6", "--retry-all-errors", "-o", tmp, f"{ALLEN}session_{sid}/session_{sid}.nwb"], check=True)
            f = h5py.File(tmp, "r")
            g = f["intervals/spontaneous_presentations"]
            a, b = g["start_time"][:], g["stop_time"][:]
            j = int(np.argmax(b - a))
            t0, t1 = float(a[j]), float(b[j])
            u = f["units"]
            q = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in u["quality"][:]])
            ok = ((q == "good") & (u["isi_violations"][:] < 0.5) & (u["amplitude_cutoff"][:] < 0.1)
                  & (u["presence_ratio"][:] > 0.9))
            si = u["spike_times_index"][:]
            n = len(si)
            uid = np.repeat(np.arange(n), np.diff(np.r_[0, si]))
            ds = u["spike_times"]
            keep_t, keep_u = [], []
            for c in range(0, ds.shape[0], chunk):
                x = ds[c:c + chunk]
                m = (x >= t0) & (x < t1)
                keep_t.append(x[m])
                keep_u.append(uid[c:c + chunk][m])
            T, U = np.concatenate(keep_t), np.concatenate(keep_u)
            rs = f["processing/running/running_speed"]
            rv = rs["data"][:]
            rt = rs["timestamps"][:] if "timestamps" in rs else f["processing/running/running_speed_end_times/timestamps"][:]
            sel = np.where(ok)[0]
            np.savez_compressed(p, t0=t0, t1=t1, run_v=rv.astype(np.float32), run_t=rt,
                                n_units=len(sel), **{f"s_{k}": np.sort(T[U == i]) for k, i in enumerate(sel)})
            log(f"[TD] allen {sid}: {len(sel)} units, spontaneous {t1 - t0:.0f} s")
        except Exception as ex:
            log(f"[TD] allen {sid}: failed {ex!r}")
            open(p + ".none", "w").close()
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


def read_edf(path, labels):
    with open(path, "rb") as fh:
        h = fh.read(256)
        nh = int(h[184:192])
        ns = int(h[252:256])
        nrec = int(h[236:244])
        dur = float(h[244:252])
        hh = fh.read(nh - 256)
        fld = lambda off, w: [hh[off + i * w: off + (i + 1) * w].decode().strip() for i in range(ns)]
        lab = fld(0, 16)
        o = ns * (16 + 80 + 8)
        pmin = [float(x) for x in fld(o, 8)]; o += ns * 8
        pmax = [float(x) for x in fld(o, 8)]; o += ns * 8
        dmin = [float(x) for x in fld(o, 8)]; o += ns * 8
        dmax = [float(x) for x in fld(o, 8)]; o += ns * 8 + ns * 80
        nsr = [int(x) for x in fld(o, 8)]
        raw = np.frombuffer(fh.read(), dtype="<i2")
    rec = sum(nsr)
    raw = raw[: nrec * rec].reshape(nrec, rec)
    out = {}
    off = np.r_[0, np.cumsum(nsr)]
    for want in labels:
        i = [k for k, l in enumerate(lab) if l.replace("PSG_", "") == want][0]
        d = raw[:, off[i]:off[i + 1]].ravel().astype(float)
        g = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        out[want] = (d - dmin[i]) * g + pmin[i]
    return out, nsr[0] / dur


def fetch_eeg(cache, log=print, n=40):
    os.makedirs(cache, exist_ok=True)
    for s in range(1, n + 1):
        p = os.path.join(cache, f"eeg_sub-{s}.npz")
        if os.path.exists(p) or os.path.exists(p + ".none"):
            continue
        tmp = os.path.join(cache, "tmp.edf")
        try:
            base = f"{ON}sub-{s}/eeg/sub-{s}_task-Sleep_acq-psg_"
            urllib.request.urlretrieve(base + "eeg.edf", tmp)
            with urllib.request.urlopen(base + "events.tsv") as r:
                ev = [l.split("\t") for l in r.read().decode().splitlines()]
            hdr = ev[0]
            on, sh = hdr.index("onset"), hdr.index("stage_hum")
            onset = np.array([float(e[on]) for e in ev[1:]])
            stage = np.array([int(float(e[sh])) for e in ev[1:]])
            sig, fs = read_edf(tmp, ["F3", "F4", "C3", "C4", "O1", "O2"])
            X = np.vstack([sig[c] for c in ("F3", "F4", "C3", "C4", "O1", "O2")]).astype(np.float32)
            np.savez_compressed(p, X=X, fs=fs, onset=onset, stage=stage)
            log(f"[TD] eeg sub-{s}: {X.shape[1] / fs / 3600:.1f} h")
        except Exception as ex:
            log(f"[TD] eeg sub-{s}: failed {ex!r}")
            open(p + ".none", "w").close()
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


# ----------------------------------------------------------------------------- per-session analysis
def _summ(rows):
    a = np.array(rows)
    return dict(n=len(rows), lnNT=float(a[:, 0].mean()), lnNT_sd=float(a[:, 0].std()))


def one_watson(path, out):
    from .sleep_time import SleepSession, select_units, time_count_sleep
    from .time_dissipation import bout_segments_sleep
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
    return r


def one_allen(path, out):
    from .sleep_time import decode_mi
    rng = np.random.default_rng(zlib.crc32(os.path.basename(path).encode()))
    z = np.load(path)
    n = int(z["n_units"])
    t0, t1 = float(z["t0"]), float(z["t1"])
    sp = [z[f"s_{i}"] for i in range(n)]
    dur = t1 - t0
    units = [i for i in range(n) if len(sp[i]) / dur >= 0.1]
    units = sorted(sorted(units, key=lambda i: -len(sp[i]))[:150])      # amendment A2
    r = dict(session=os.path.basename(path)[:-4], n_units=len(units))
    if len(units) < 20:
        return r
    L = 1200
    edges = t0 + np.arange(int(dur / B) + 1) * B
    X = np.array([np.histogram(sp[i], edges)[0] for i in units], np.int32)
    m = X.shape[1] // L
    stretches = [X[:, i * L:(i + 1) * L] for i in range(m)]
    rv, rt = z["run_v"], z["run_t"]
    speed = []
    for i in range(m):
        a, b = edges[i * L], edges[(i + 1) * L]
        w = (rt >= a) & (rt < b)
        speed.append(float(np.mean(rv[w])) if w.any() else float("nan"))
    speed = np.array(speed)
    okk = np.isfinite(speed)
    q = np.quantile(speed[okk], [1 / 3, 2 / 3])
    grp = np.where(speed <= q[0], 0, np.where(speed <= q[1], 1, 2))
    names = ("low", "mid", "high")
    tc, segs = {}, {}
    for g in range(3):
        idx = [i for i in range(m) if okk[i] and grp[i] == g]
        if len(idx) < 3:
            return dict(r, skipped="tercile with < 3 stretches")
        rows = [decode_mi(stretches[i], 12, rng, 20) for i in idx]
        tc[names[g]] = dict(_summ(rows), speed=float(np.mean(speed[idx])))
        segs[names[g]] = [stretches[i] for i in idx]
    st = irrev_states(segs, rng)
    r.update(time=tc, states=st, speed=speed.tolist())
    return r


BANDS = ((0.5, 4), (4, 8), (8, 12), (12, 16), (16, 30))
EEG_STAGE = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}


def eeg_features(x, fs, win=0.5):
    """x: channels x samples -> features (channels*5) x windows (log band power), plus broadband power."""
    nw = int(round(win * fs))
    n = x.shape[1] // nw
    seg = x[:, : n * nw].reshape(x.shape[0], n, nw)
    seg = seg - seg.mean(2, keepdims=True)
    F = np.abs(np.fft.rfft(seg * np.hanning(nw), axis=2)) ** 2
    fr = np.fft.rfftfreq(nw, 1 / fs)
    feats, bb = [], []
    for lo, hi in BANDS:
        m = (fr >= lo) & (fr < hi)
        if not m.any():                      # 0.5 s windows: 2 Hz resolution; lowest band uses bin 0.5-4 Hz
            m = (fr > 0) & (fr < hi)
        feats.append(np.log(F[:, :, m].sum(2) + 1e-6))
    bbm = (fr > 0) & (fr < 30)
    return np.concatenate(feats, 0), F[:, :, bbm].sum(2).mean(0)


def decode_mi_feat(Fe, K, rng, nperm=20, blk=2):
    """decode_mi for real-valued features (features x windows), CV by alternating blocks of blk windows."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from .sleep_time import _mi_confusion
    n = Fe.shape[1]
    F = Fe.T
    y = (np.arange(n) * K // n).astype(int)
    fold = (np.arange(n) // blk) % 2

    def cv(lab):
        yh = np.empty(n, int)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            yh[te] = LDA(solver="lsqr", shrinkage="auto").fit(F[tr], lab[tr]).predict(F[te])
        return _mi_confusion(lab, yh, K)

    I = cv(y)
    return I - float(np.mean([cv(rng.permutation(y)) for _ in range(nperm)])), I


def one_eeg(path, out):
    rng = np.random.default_rng(zlib.crc32(os.path.basename(path).encode()))
    z = np.load(path)
    X, fs, onset, stage = z["X"].astype(float), float(z["fs"]), z["onset"], z["stage"]
    r = dict(session=os.path.basename(path)[:-4])
    # state-pure 60 s stretches = pairs of consecutive same-stage 30 s epochs; bouts = runs of epochs
    bouts = {}
    i = 0
    while i < len(stage):
        j = i
        while j + 1 < len(stage) and stage[j + 1] == stage[i] and abs(onset[j + 1] - onset[j] - 30) < 1e-6:
            j += 1
        if stage[i] in EEG_STAGE:
            bouts.setdefault(EEG_STAGE[stage[i]], []).append((onset[i], onset[j] + 30))
        i = j + 1
    feats, bbp, raw = {}, {}, {}
    for st, bl in bouts.items():
        fl, bl_p, rl = [], [], []
        for a, b in bl:
            s0, s1 = int(a * fs), min(int(b * fs), X.shape[1])
            if s1 - s0 < 2 * fs:
                continue
            Fe, bb = eeg_features(X[:, s0:s1], fs)
            fl.append(Fe)
            bl_p.append(bb)
            rl.append(X[:, s0:s1:int(round(fs / 64))])
        if fl:
            feats[st], bbp[st], raw[st] = fl, bl_p, rl
    # time count: 60 s stretches (120 windows), same number per stage (min available, 3..20)
    strs = {st: [f[:, i:i + 120] for f in v for i in range(0, f.shape[1] - 119, 120)] for st, v in feats.items()}
    avail = [len(v) for v in strs.values() if len(v) >= 3]
    if "W" not in strs or len(strs["W"]) < 3 or not avail:
        return dict(r, skipped="too few wake stretches")
    m = min(min(avail), 20)
    tc = {}
    for st, v in strs.items():
        if len(v) < 3:
            continue
        idx = np.sort(rng.choice(len(v), m, replace=False))
        rows = [decode_mi_feat(v[i], 12, rng, 20) for i in idx]
        tc[st] = dict(_summ(rows), power=float(np.mean(np.concatenate([bbp[st][0]] + bbp[st][1:]))))
    # irreversibility: E1 on top-5 PCs of features at 0.5, 1, 5 s (window averages); raw 64 Hz lag 1
    res = {}
    samp = []
    for st, v in feats.items():
        tot = 0
        for k in rng.permutation(len(v)):
            samp.append(v[k])
            tot += v[k].shape[1] * 0.5
            if tot >= 600:
                break
    P = np.concatenate(samp, 1)
    mu = P.mean(1)
    W = np.linalg.svd(P - mu[:, None], full_matrices=False)[0][:, :5]
    R = np.concatenate([x[:, ::1] for st in raw for x in raw[st][:4]], 1)
    Wr = np.linalg.svd(R - R.mean(1, keepdims=True), full_matrices=False)[0][:, :5]
    for st, v in feats.items():
        d = dict(power=float(np.mean(np.concatenate(bbp[st]))), T=float(sum(x.shape[1] for x in v) * 0.5))
        for tau, f in ((0.5, 1), (1.0, 2), (5.0, 10)):
            segs = []
            for x in v:
                nn = (x.shape[1] // f) * f
                y = x[:, :nn].reshape(x.shape[0], -1, f).mean(2)
                segs.append(W.T @ (y - mu[:, None]))
            e = gauss_irrev(segs, 1)
            d[f"E1_k5_t{tau}"], d[f"E1cv_k5_t{tau}"], d[f"npairs_t{tau}"] = e["dv"], e["cv"], e["n"]
        segs = [Wr.T @ (x - x.mean(1, keepdims=True)) for x in raw[st]]
        e = gauss_irrev(segs, 1)
        d["E1_k5_t0.016"], d["E1cv_k5_t0.016"] = e["dv"], e["cv"]
        res[st] = d
    r.update(time=tc, states=res)
    return r


def one(kind, path, out):
    fn = dict(watson=one_watson, allen=one_allen, eeg=one_eeg)[kind]
    r = fn(path, out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, os.path.basename(path)[:-4] + ".json"), "w") as f:
        json.dump(r, f, default=float)


if __name__ == "__main__":
    cmd, kind, cache = sys.argv[1], sys.argv[2], sys.argv[3]
    if cmd == "fetch":
        if kind == "allen" and len(sys.argv) > 4:
            fetch_allen(cache, shard=int(sys.argv[4]), nshard=int(sys.argv[5]))
        else:
            dict(watson=fetch_watson, allen=fetch_allen, eeg=fetch_eeg)[kind](cache)
    else:
        import glob
        run_parallel([(kind, p) for p in sorted(glob.glob(os.path.join(cache, "*.npz")))], sys.argv[4])
