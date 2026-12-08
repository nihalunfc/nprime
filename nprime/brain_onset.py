"""Study G4: does brain-wide order switch on abruptly under anaesthesia?

Pre-registered test (docs/research/BRAIN_ONSET_PREREG.md) of the prediction of the hierarchy
theorem (study G3, paper "When is something emergent?" v2.0): when coupling between brain areas
rises, brain-wide order should appear abruptly (first order) and before the linear rule g2 = 1.

Data: DANDI:000458 (Claar, Rembado et al. 2023), Neuropixels in mouse cortex, thalamus and
hippocampus, awake -> isoflurane induction -> isoflurane. NWB files are read over HTTP range
requests (h5py + remfile); only the units table, epochs, trials and running speed are fetched
and cached as small .npz files.

    nprime brain-onset --cache DIR [--out DIR]
"""
import collections
import json
import math
import os
import time

import numpy as np

from .emergence_hierarchy import analyse_hierarchy, gauss_C, _kl_counts, _subg_ratio

DANDI = "https://dandiarchive.s3.amazonaws.com/"
DANDISET = "000458"
MIN_UNITS = 20
MIN_RATE = 0.1
EXCL = (-0.05, 1.0)       # seconds around every stimulus that are excluded


# ----------------------------------------------------------------------------- data
def list_sessions():
    import urllib.request
    with urllib.request.urlopen(f"{DANDI}dandisets/{DANDISET}/draft/assets.jsonld") as r:
        assets = json.load(r)
    out = {}
    for a in assets:
        if a["contentSize"] < 1e9:      # the small files hold EEG only, no units table
            continue
        name = a["path"].split("/")[1].replace("_behavior+ecephys.nwb", "")
        out[name] = [u for u in a["contentUrl"] if "s3" in u][0]
    return out


def extract(url, out):
    """Fetch units (Allen quality filters), epochs, trials and running speed into an .npz."""
    import h5py
    import remfile
    f = h5py.File(remfile.File(url, verbose=False), "r")
    dec = lambda x: x.decode() if isinstance(x, bytes) else str(x)
    if "units" not in f:
        return False
    u = f["units"]
    loc = np.array([dec(x) for x in u["location"][:]])
    ok = (u["isi_violations"][:] < 0.5) & (u["amplitude_cutoff"][:] < 0.1) & (u["presence_ratio"][:] > 0.9)
    si = u["spike_times_index"][:]
    starts = np.r_[0, si[:-1]]
    sel = np.where(ok)[0]
    allst = u["spike_times"][:]
    e, ti = f["intervals/epochs"], f["intervals/trials"]
    rs = f["processing/behavior/BehavioralTimeSeries"]
    rs = rs[list(rs.keys())[0]]
    st = rs["starting_time"]
    np.savez_compressed(
        out, unit_ids=sel, loc=loc[sel], **{f"s_{i}": allst[starts[i]:si[i]] for i in sel},
        ep_start=e["start_time"][:], ep_stop=e["stop_time"][:], ep_tags=np.array([dec(x) for x in e["tags"][:]]),
        tr_start=ti["start_time"][:], tr_stop=ti["stop_time"][:],
        tr_epoch=np.array([dec(x) for x in ti["behavioral_epoch"][:]]),
        tr_type=np.array([dec(x) for x in ti["stimulus_type"][:]]),
        run=rs["data"][:].astype(np.float32), run_t0=float(st[()]), run_rate=float(st.attrs["rate"]))
    return True


def fetch_all(cache, log=print):
    os.makedirs(cache, exist_ok=True)
    paths = {}
    for name, url in list_sessions().items():
        p = os.path.join(cache, name + ".npz")
        if os.path.exists(p + ".nounits"):
            continue
        if not os.path.exists(p):
            log(f"[G4] fetching {name}")
            try:
                if not extract(url, p):
                    open(p + ".nounits", "w").close()
                    continue
            except Exception as ex:     # network refused: skip, keep the rest
                log(f"[G4] {name}: failed ({ex})")
                continue
        paths[name] = p
    return paths


def is_area(label):
    return bool(label) and label[0].isupper() and label not in ("root", "grey")


class Session:
    def __init__(self, path):
        z = np.load(path)
        self.name = os.path.basename(path)[:-4]
        self.loc = z["loc"]
        self.spikes = [z[f"s_{i}"] for i in z["unit_ids"]]
        tags = list(z["ep_tags"])
        self.ind = (float(z["ep_start"][tags.index("isoflurane_induction")]),
                    float(z["ep_stop"][tags.index("isoflurane_induction")]))
        self.stim = np.sort(z["tr_start"])
        ep = z["tr_epoch"]
        iso = z["tr_start"][ep == "isoflurane"]
        rec = z["tr_start"][ep == "recovery"] if (ep == "recovery").any() else np.array([])
        # awake: from the first recorded spike (+1 s; before it every bin is empty) to induction
        first = min(float(x.min()) for x in self.spikes if len(x))
        self.awake = (first + 1.0, self.ind[0])
        # anaesthesia: after induction, up to the end of the last isoflurane trial (+ its window)
        self.anaes = (self.ind[1], float(iso.max()) + EXCL[1])
        self.recovery = (float(rec.min()) - 5.0, float(rec.max()) + EXCL[1]) if len(rec) else None
        aw = self.stim[self.stim < self.ind[0]]
        self.gap = (float(aw.max()) + EXCL[1], float(iso.min()) + EXCL[0])   # stimulus-free stretch
        self.run = z["run"]
        self.run_t0, self.run_rate = float(z["run_t0"]), float(z["run_rate"])
        self.tmax = max(float(s.max()) for s in self.spikes if len(s))

    def bins(self, t0, t1, b):
        edges = np.arange(t0, t1 + 1e-9, b)
        centres = edges[:-1] + b / 2
        keep = np.ones(len(centres), bool)
        lo = np.searchsorted(self.stim, edges[:-1] - EXCL[1], "left")
        hi = np.searchsorted(self.stim, edges[1:] - EXCL[0], "left")
        keep &= hi == lo          # no stimulus whose exclusion window overlaps the bin
        return edges, keep

    def counts(self, units, t0, t1, b):
        edges, keep = self.bins(t0, t1, b)
        X = np.array([np.histogram(self.spikes[i], edges)[0] for i in units], dtype=np.int32)
        return X[:, keep], (edges[:-1] + b / 2)[keep]

    def running(self, centres):
        idx = np.clip(((centres - self.run_t0) * self.run_rate).astype(int), 0, len(self.run) - 1)
        return self.run[idx]


def select_units(S, b=0.05):
    """Allen filters were applied at extraction; here: area labels, >= MIN_RATE in both states,
    areas with >= MIN_UNITS units."""
    def rate(i, seg):
        edges, keep = S.bins(seg[0], seg[1], b)
        return np.histogram(S.spikes[i], edges)[0][keep].sum() / (keep.sum() * b)
    cand = [i for i in range(len(S.spikes)) if is_area(S.loc[i])]
    good = [i for i in cand if rate(i, S.awake) >= MIN_RATE and rate(i, S.anaes) >= MIN_RATE]
    cnt = collections.Counter(S.loc[good])
    areas = sorted([a for a, c in cnt.items() if c >= MIN_UNITS], key=lambda a: -cnt[a])
    units = [i for i in good if S.loc[i] in areas]
    return units, np.array(S.loc[units]), areas


# ----------------------------------------------------------------------------- statistics
def bimodality(x):
    from scipy.stats import kurtosis, skew
    import diptest
    n = len(x)
    g, k = skew(x, bias=False), kurtosis(x, bias=False)
    bc = (g * g + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    xs = x if n <= 20000 else np.random.default_rng(0).choice(x, 20000, replace=False)
    # jitter integer counts so the dip test sees a continuous variable
    xs = xs + np.random.default_rng(1).uniform(-0.5, 0.5, len(xs))
    dip, p = diptest.diptest(xs)
    return dict(bc=float(bc), dip=float(dip), dip_p=float(p), bimodal=bool(bc > 5 / 9 and p < 0.01))


def lnR(B, blk):
    """ln of the brain variance ratio and of each area's internal ratio, from a binary matrix."""
    Mb = np.array([B[ix].sum(0) for ix in blk], float)
    v = Mb.var(1)
    R = Mb.sum(0).var() / v.sum()
    Rb = [v[j] / B[ix].var(1).sum() for j, ix in enumerate(blk)]
    return math.log(R), [math.log(r) if r > 0 else float("nan") for r in Rb]


def state_stats(B, lab, areas, rng):
    r = analyse_hierarchy(B, lab, areas, rng)
    blk = [np.where(lab == a)[0] for a in areas]
    Stot = B.sum(0).astype(float)
    r["C_brain_net"] = r["C_brain"] - r["C_brain_floor"]
    r["bimodality"] = bimodality(Stot)
    r["subg_median"] = float(np.median(r["subg"]))
    # drop the long per-pair lists from the json
    for k in ("corr_true", "corr_pred"):
        r.pop(k)
    return r


def brain_C(B, blk, rng, nshift=20):
    Mb = np.array([B[ix].sum(0) for ix in blk], np.int32)
    T = Mb.shape[1]
    Stot = Mb.sum(0)
    K = B.shape[0] + 1
    nulls = [np.array([np.roll(m, rng.integers(T)) for m in Mb]).sum(0) for _ in range(nshift)]
    C = _kl_counts(Stot, np.concatenate(nulls), K)
    fl = float(np.mean([_kl_counts(nulls[i], np.concatenate(nulls[:i] + nulls[i + 1:]), K) for i in range(5)]))
    v = Mb.astype(float).var(1)
    R = Stot.astype(float).var() / v.sum()
    return C - fl, gauss_C(R)


def thin_to(X, target_rate, b, rng):
    """Delete spikes at random so that each neuron's rate is at most target_rate (per neuron)."""
    rate = X.sum(1) / (X.shape[1] * b)
    keep = np.clip(target_rate / np.maximum(rate, 1e-12), 0, 1)
    return rng.binomial(X, keep[:, None])


def logistic_fit(t, y):
    from scipy.optimize import curve_fit
    f = lambda t, a, bb, t0, w: a + bb / (1 + np.exp(np.clip(-(t - t0) / w, -500, 500)))
    n = len(t)
    best = None
    for t0 in np.linspace(t.min(), t.max(), 9):
        for w in (3.0, 15.0, 60.0):
            try:
                p, _ = curve_fit(f, t, y, p0=[y[:5].mean(), y[-5:].mean() - y[:5].mean(), t0, w],
                                 bounds=([-np.inf, -np.inf, t.min() - 300, 0.5], [np.inf, np.inf, t.max() + 300, 2000]),
                                 maxfev=20000)
            except Exception:
                continue
            rss = float(((f(t, *p) - y) ** 2).sum())
            if best is None or rss < best[1]:
                best = (p, rss)
    if best is None:
        return None
    p, rss = best
    A = np.c_[np.ones(n), t]
    co = np.linalg.lstsq(A, y, rcond=None)[0]
    rss_lin = float(((A @ co - y) ** 2).sum())
    bic = lambda rss, k: n * math.log(max(rss, 1e-300) / n) + k * math.log(n)
    return dict(a=float(p[0]), b=float(p[1]), t0=float(p[2]), w=float(p[3]), rise_10_90=float(4.394 * p[3]),
                dBIC=float(bic(rss_lin, 2) - bic(rss, 4)), rss=rss, rss_lin=rss_lin, n=n)


def time_course(S, units, lab, areas, b=0.05, win=20.0, step=5.0, seg=None):
    seg = seg or S.gap
    X, c = S.counts(units, seg[0], seg[1], b)
    B = (X > 0).astype(np.int8)
    blk = [np.where(lab == a)[0] for a in areas]
    ts, ys, yb = [], [], []
    for t in np.arange(seg[0], seg[1] - win + 1e-9, step):
        m = (c >= t) & (c < t + win)
        if m.sum() < 0.8 * win / b:
            continue
        y, yy = lnR(B[:, m], blk)
        ts.append(t + win / 2)
        ys.append(y)
        yb.append(yy)
    return np.array(ts), np.array(ys), np.array(yb)


def awake_window_sd(S, units, lab, areas, b=0.05, win=20.0):
    X, c = S.counts(units, S.awake[0], S.awake[1], b)
    B = (X > 0).astype(np.int8)
    blk = [np.where(lab == a)[0] for a in areas]
    L = int(win / b)
    ys = [lnR(B[:, i:i + L], blk)[0] for i in range(0, B.shape[1] - L + 1, L)]
    ys = np.array(ys)
    ys = ys[np.isfinite(ys)]
    return float(np.std(ys, ddof=1)), len(ys)


# ----------------------------------------------------------------------------- per session
def analyse_session(S, rng, log=print, quick=False):
    out = dict(session=S.name, induction=S.ind, gap=S.gap, awake=S.awake, anaes=S.anaes,
               recovery=S.recovery)
    units, lab, areas = select_units(S)
    out.update(areas=list(areas), n_units=[int((lab == a).sum()) for a in areas])
    if len(areas) < 3:
        out["skipped"] = f"{len(areas)} areas with >= {MIN_UNITS} units"
        return out
    blk = [np.where(lab == a)[0] for a in areas]
    # ---- state level, three bin sizes
    states = {}
    for b in ((0.05,) if quick else (0.02, 0.05, 0.1)):
        for nm, seg in (("awake", S.awake), ("anaes", S.anaes)):
            X, c = S.counts(units, seg[0], seg[1], b)
            B = (X > 0).astype(np.int8)
            r = state_stats(B, lab, areas, rng)
            r.update(T=int(B.shape[1]), rate=float(X.sum() / (X.size * b)))
            states[f"{nm}_{int(b * 1000)}ms"] = r
    out["states"] = states
    a, n = states["awake_50ms"], states["anaes_50ms"]
    log(f"[G4] {S.name}: {len(areas)} areas {len(units)} units | C_brain awake {a['C_brain_net']:.3f} "
        f"anaes {n['C_brain_net']:.3f} nats | g2 {a['g2']:.2f} -> {n['g2']:.2f} | BC {a['bimodality']['bc']:.2f}"
        f" -> {n['bimodality']['bc']:.2f}")
    # ---- controls at 50 ms
    b = 0.05
    Xa, ca = S.counts(units, S.awake[0], S.awake[1], b)
    Xn, cn = S.counts(units, S.anaes[0], S.anaes[1], b)
    ra, rn = Xa.sum(1) / (Xa.shape[1] * b), Xn.sum(1) / (Xn.shape[1] * b)
    target = np.minimum(ra, rn)
    nrep = 3 if quick else 10
    th = dict(awake=[], anaes=[])
    for _ in range(nrep):
        th["awake"].append(brain_C((thin_to(Xa, target, b, rng) > 0).astype(np.int8), blk, rng)[0])
        th["anaes"].append(brain_C((thin_to(Xn, target, b, rng) > 0).astype(np.int8), blk, rng)[0])
    nmin = min(len(ix) for ix in blk)
    sub = dict(awake=[], anaes=[])
    Ba, Bn = (Xa > 0).astype(np.int8), (Xn > 0).astype(np.int8)
    for _ in range(nrep):
        pick = np.concatenate([rng.choice(ix, nmin, replace=False) for ix in blk])
        lab2 = lab[pick]
        blk2 = [np.where(lab2 == a)[0] for a in areas]
        sub["awake"].append(brain_C(Ba[pick], blk2, rng)[0])
        sub["anaes"].append(brain_C(Bn[pick], blk2, rng)[0])
    spd = S.running(ca)
    still, runm = spd < 1.0, spd >= 1.0
    run_split = {}
    for nm, m in (("still", still), ("running", runm)):
        run_split[nm] = dict(frac=float(m.mean()),
                             C_brain=brain_C(Ba[:, m], blk, rng)[0] if m.sum() > 2000 else None)
    out["controls"] = dict(
        rate_matched={k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in th.items()},
        unit_matched=dict(n_per_area=int(nmin), **{k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in sub.items()}),
        awake_running=run_split,
        rates=dict(awake=float(ra.mean()), anaes=float(rn.mean())))
    # ---- time course through induction
    tc = {}
    for win in ((20.0,) if quick else (10.0, 20.0, 30.0)):
        t, y, yb = time_course(S, units, lab, areas, win=win, step=win / 4)
        ok = np.isfinite(y)
        t, y, yb = t[ok], y[ok], yb[ok]
        fit = logistic_fit(t, y) if len(t) > 8 else None
        sd, nw = awake_window_sd(S, units, lab, areas, win=win)
        area_fits = []
        if fit is not None:
            for j, ar in enumerate(areas):
                ok = np.isfinite(yb[:, j])
                fa = logistic_fit(t[ok], yb[ok, j]) if ok.sum() > 8 else None
                area_fits.append(dict(area=ar, **(fa or {})))
        tc[f"{int(win)}s"] = dict(t=t.tolist(), lnR=y.tolist(), lnR_area=yb.tolist(), fit=fit,
                                  awake_sd=sd, awake_windows=nw, area_fits=area_fits)
    out["time_course"] = tc
    # ---- g2 just before / after the brain onset (P7, exploratory), 60 s windows
    f20 = tc["20s"]["fit"]
    if f20 is not None:
        p7 = {}
        for nm, (t0, t1) in (("before", (f20["t0"] - 70, f20["t0"] - 10)), ("after", (f20["t0"] + 10, f20["t0"] + 70))):
            t0, t1 = max(t0, S.gap[0]), min(t1, S.gap[1])
            if t1 - t0 < 30:
                continue
            X, _ = S.counts(units, t0, t1, b)
            B = (X > 0).astype(np.int8)
            r = analyse_hierarchy(B, lab, areas, rng, nshift=5)
            p7[nm] = dict(window=(t0, t1), g2=r["g2"], C_brain_gauss=r["C2_gauss_meas"])
        out["p7"] = dict(subg_awake_median=a["subg_median"], **p7)
    # ---- recovery (exploratory): same time course from the last isoflurane trial onwards
    if S.recovery is not None and not quick:
        seg = (float(S.stim[S.stim < S.recovery[0] + 5].max()) + EXCL[1], S.recovery[0] + 5 + EXCL[0])
        if seg[1] - seg[0] > 60:
            t, y, _ = time_course(S, units, lab, areas, seg=seg)
            out["recovery_course"] = dict(seg=seg, t=t.tolist(), lnR=y.tolist(),
                                          fit=logistic_fit(t, y) if len(t) > 8 else None)
    return out


# ----------------------------------------------------------------------------- verdicts
def verdicts(rows):
    rows = [r for r in rows if "states" in r]
    n = len(rows)
    a = [r["states"]["awake_50ms"] for r in rows]
    s = [r["states"]["anaes_50ms"] for r in rows]
    p1 = sum(y["C_brain_net"] > x["C_brain_net"] for x, y in zip(a, s))
    em_an = [y["C_brain_net"] >= 1 for y in s]
    em_aw = [x["C_brain_net"] >= 1 for x in a]
    P2 = sum(em_an) > n / 2 and sum(not e for e in em_aw) > n / 2
    p3 = [y["g2"] < 1 for y, e in zip(s, em_an) if e]
    P3 = bool(p3) and sum(p3) > len(p3) / 2
    elig, abrupt = [], []
    for r in rows:
        tc = r["time_course"]["20s"]
        f = tc["fit"]
        if f is None or not f["b"] > 3 * tc["awake_sd"]:      # signed: a rise of order
            continue
        elig.append(r["session"])
        if f["rise_10_90"] <= 60 and f["dBIC"] >= 10:
            abrupt.append(r["session"])
    P4 = bool(elig) and len(abrupt) > len(elig) / 2
    wide = []
    for r in rows:
        if r["session"] not in abrupt:
            continue
        tc = r["time_course"]["20s"]
        t0 = tc["fit"]["t0"]
        ts = [f["t0"] for f in tc["area_fits"] if "t0" in f and abs(f["b"]) > 3 * tc["awake_sd"]]
        # ("every area with a valid fit": areas whose fitted change, up or down, exceeds 3 awake SD)
        if not ts:
            continue
        q = np.percentile(ts, [25, 75])
        wide.append(bool(q[1] - q[0] <= 30 and all(abs(x - t0) <= 60 for x in ts)))
    P5 = bool(wide) and sum(wide) > len(wide) / 2
    bi_an = sum(y["bimodality"]["bimodal"] for y in s)
    bi_aw = sum(not x["bimodality"]["bimodal"] for x in a)
    P6 = bi_an > n / 2 and bi_aw > n / 2
    overall = ("supported" if (P2 and P4 and P5 and P6) else
               "partly supported" if (P4 or P6) else "not supported")
    return dict(n_sessions=n, P1=dict(count=p1, pass_=p1 >= 0.75 * n),
                P2=dict(emergent_anaes=sum(em_an), not_emergent_awake=sum(not e for e in em_aw), pass_=P2),
                P3=dict(g2_below_1=sum(p3), of=len(p3), pass_=P3),
                P4=dict(eligible=elig, abrupt=abrupt, pass_=P4),
                P5=dict(brain_wide=sum(wide), of=len(wide), pass_=P5),
                P6=dict(bimodal_anaes=bi_an, unimodal_awake=bi_aw, pass_=P6),
                overall=overall)


def run(cache, out="brain_onset", quick=False, log=print, only=None, workers=1):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    paths = fetch_all(cache, log)
    if workers > 1 and only is None:
        import subprocess
        import sys
        todo = [n for n in sorted(paths) if not os.path.exists(os.path.join(out, "sessions", n + ".json"))]
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        for k in range(0, len(todo), workers):
            procs = [subprocess.Popen([sys.executable, "-m", "nprime.brain_onset", cache, out, n], env=env)
                     for n in todo[k:k + workers]]
            for pr in procs:
                pr.wait()
    rows = []
    for name in sorted(paths):
        if only and name not in only:
            continue
        pj = os.path.join(out, "sessions", name + ".json")
        if os.path.exists(pj) and not quick:
            with open(pj) as f:
                rows.append(json.load(f))
            continue
        if only is None and workers > 1:
            continue
        S = Session(paths[name])
        rng = np.random.default_rng(int(name.split("_")[0][4:]))   # seed = subject id
        try:
            r = analyse_session(S, rng, log, quick)
        except Exception as ex:
            log(f"[G4] {name}: analysis failed ({ex!r})")
            r = dict(session=name, skipped=f"error {ex!r}")
        if not quick:
            os.makedirs(os.path.dirname(pj), exist_ok=True)
            with open(pj, "w") as f:
                json.dump(r, f, default=float)
        rows.append(r)
    res = dict(study="G4 brain-wide emergence onset under anaesthesia", dandiset=f"DANDI:{DANDISET}",
               prereg="docs/research/BRAIN_ONSET_PREREG.md", sessions=rows, verdicts=verdicts(rows),
               seconds=time.time() - t0)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


if __name__ == "__main__":      # worker: one session
    import sys
    run(sys.argv[1], sys.argv[2], only=sys.argv[3:])
