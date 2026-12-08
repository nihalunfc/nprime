"""Study G5: brain-wide emergence in natural sleep, and the brain's time count N_T.

Pre-registration: docs/research/SLEEP_TIME_PREREG.md. Sleep data: DANDI:000061 (rats) and
DANDI:001695 (mice), fetched by nprime/sleep_data.py. Isoflurane: DANDI:000458 via study G4.

    nprime sleep-time --cache DIR --g4cache DIR [--out DIR]
"""
import json
import math
import os
import time

import numpy as np

from .brain_onset import (EXCL, Session as G4Session, analyse_hierarchy, bimodality, brain_C,
                          logistic_fit, lnR, select_units as g4_select, thin_to)

B = 0.05
MIN_UNITS = 20
MIN_RATE = 0.1
STATES = ("wake", "nrem", "rem")


# ----------------------------------------------------------------------------- sleep sessions
class SleepSession:
    def __init__(self, path):
        z = np.load(path)
        self.name = os.path.basename(path)[:-4]
        self.dataset = self.name.split("_")[0]
        self.area = z["area"]
        self.spikes = [z[f"s_{i}"] for i in range(int(z["n_units"]))]
        lab, a, b = z["st_label"], z["st_start"], z["st_stop"]
        o = np.argsort(a)
        self.bouts = [(str(l), float(s), float(e)) for l, s, e in zip(lab[o], a[o], b[o]) if e > s]

    def state_bouts(self, st):
        return [(s, e) for l, s, e in self.bouts if l == st]

    def counts_bouts(self, units, bouts):
        Xs = []
        for s, e in bouts:
            edges = np.arange(s, e - B + 1e-9, B)
            if len(edges) < 2:
                continue
            Xs.append(np.array([np.histogram(self.spikes[i], edges)[0] for i in units], np.int32))
        return np.concatenate(Xs, 1) if Xs else np.zeros((len(units), 0), np.int32)

    def counts(self, units, t0, t1):
        edges = np.arange(t0, t1 + 1e-9, B)
        return np.array([np.histogram(self.spikes[i], edges)[0] for i in units], np.int32)


def is_area(a):
    return a not in ("unknown", "", "?") and "/" not in a


def select_units(S):
    dur = {st: sum(e - s for s, e in S.state_bouts(st)) for st in ("wake", "nrem")}
    good = []
    for i, sp in enumerate(S.spikes):
        ok = True
        for st in ("wake", "nrem"):
            n = sum(((sp >= s) & (sp < e)).sum() for s, e in S.state_bouts(st))
            ok &= dur[st] > 0 and n / dur[st] >= MIN_RATE
        if ok:
            good.append(i)
    import collections
    cnt = collections.Counter(S.area[good])
    areas = sorted([a for a, c in cnt.items() if c >= MIN_UNITS and is_area(a)], key=lambda a: -cnt[a])
    units_area = [i for i in good if S.area[i] in areas]
    return good, units_area, np.array(S.area[units_area]), areas


# ----------------------------------------------------------------------------- time count
def _mi_confusion(y, yhat, K):
    M = np.zeros((K, K))
    np.add.at(M, (y, yhat), 1)
    P = M / M.sum()
    px, py = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    nz = P > 0
    return float((P[nz] * np.log(P[nz] / (px @ py)[nz])).sum())


def decode_mi(X, K, rng, nperm=20):
    """X: units x bins (one stretch, bins in time order). Instants = K equal blocks.
    Two-fold CV by alternating 1 s blocks. Returns plug-in MI minus permutation mean."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    n = X.shape[1]
    F = np.sqrt(X.T.astype(float))
    keep = F.std(0) > 0
    F = F[:, keep]
    if F.shape[1] == 0:
        return 0.0, 0.0
    y = (np.arange(n) * K // n).astype(int)
    fold = (np.arange(n) // int(round(1.0 / B))) % 2

    def cv(lab):
        yh = np.empty(n, int)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            m = LDA(solver="lsqr", shrinkage="auto").fit(F[tr], lab[tr])
            yh[te] = m.predict(F[te])
        return _mi_confusion(lab, yh, K)

    I = cv(y)
    null = [cv(rng.permutation(y)) for _ in range(nperm)]
    return I - float(np.mean(null)), I


def entropy_measures(X, edges_q):
    S = X.sum(0) if X.ndim == 2 else X
    p = np.bincount(S) / len(S)
    H = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    q = np.searchsorted(edges_q, S, side="right")
    L = len(edges_q) + 1
    J = np.zeros((L, L))
    np.add.at(J, (q[:-1], q[1:]), 1)
    J += 0.5
    J /= J.sum()
    sig = float((J * np.log(J / J.T)).sum())
    return H, sig


def stretches_from_bouts(bouts, L=60.0):
    out = []
    for s, e in bouts:
        t = s
        while t + L <= e:
            out.append((t, t + L))
            t += L
    return out


def time_count_sleep(S, units, rng, K=12, nmax=20, thin_target=None, nperm=20):
    """Per state: list of stretches -> (lnNT, I_raw, H, sigma, rate)."""
    st_str = {st: stretches_from_bouts(S.state_bouts(st)) for st in STATES}
    # same number of stretches in every state that has at least 3 (pre-registered)
    avail = [len(st_str[st]) for st in STATES if len(st_str[st]) >= 3]
    if len(st_str["wake"]) < 3 or len(st_str["nrem"]) < 3:
        return None
    m = min(min(avail), nmax)
    # quantile edges of the brain total over the session (pooled over states)
    allS = []
    res = {}
    picks = {}
    for st in STATES:
        if len(st_str[st]) < 3:
            continue
        idx = np.sort(rng.choice(len(st_str[st]), m, replace=False))
        picks[st] = [st_str[st][i] for i in idx]
    Xs = {st: [S.counts(units, a, b)[:, :int(round(60 / B))] for a, b in v] for st, v in picks.items()}
    for st, v in Xs.items():
        allS += [x.sum(0) for x in v]
    edges_q = np.unique(np.quantile(np.concatenate(allS), np.linspace(0, 1, 9)[1:-1]))
    for st, v in Xs.items():
        rows = []
        for x in v:
            if thin_target is not None:
                x = thin_to(x, thin_target, B, rng)
            mi, raw = decode_mi(x, K, rng, nperm)
            H, sig = entropy_measures(x, edges_q)
            rows.append((mi, raw, H, sig, float(x.sum() / (x.size * B))))
        a = np.array(rows)
        res[st] = dict(n=len(rows), lnNT=float(a[:, 0].mean()), lnNT_sd=float(a[:, 0].std()),
                       I_raw=float(a[:, 1].mean()), H=float(a[:, 2].mean()), sigma=float(a[:, 3].mean()),
                       rate=float(a[:, 4].mean()))
    return res


# ----------------------------------------------------------------------------- sleep emergence
def transitions(S, pre=60.0, post=120.0, tol=1.0):
    out = []
    for (l1, s1, e1), (l2, s2, e2) in zip(S.bouts[:-1], S.bouts[1:]):
        if l1 == "wake" and l2 == "nrem" and abs(s2 - e1) <= tol and e1 - s1 >= pre and e2 - s2 >= post:
            out.append(s2)
    return out


def transition_course(S, units, lab, areas, t_on, win=10.0, step=2.5, pre=60.0, post=120.0):
    X = S.counts(units, t_on - pre, t_on + post)
    Bm = (X > 0).astype(np.int8)
    blk = [np.where(lab == a)[0] for a in areas]
    c = t_on - pre + B / 2 + np.arange(Bm.shape[1]) * B
    ts, ys, yb = [], [], []
    for t in np.arange(t_on - pre, t_on + post - win + 1e-9, step):
        m = (c >= t) & (c < t + win)
        y, yy = lnR(Bm[:, m], blk)
        ts.append(t + win / 2 - t_on)
        ys.append(y)
        yb.append(yy)
    return np.array(ts), np.array(ys), np.array(yb)


def wake_sd(S, units, lab, areas, win=10.0):
    blk = [np.where(lab == a)[0] for a in areas]
    ys = []
    for s, e in S.state_bouts("wake"):
        if e - s < win:
            continue
        Bm = (S.counts(units, s, s + win * int((e - s) // win)) > 0).astype(np.int8)
        L = int(round(win / B))
        for i in range(0, Bm.shape[1] - L + 1, L):
            y = lnR(Bm[:, i:i + L], blk)[0]
            if np.isfinite(y):
                ys.append(y)
        if len(ys) > 400:
            break
    return float(np.std(ys, ddof=1)) if len(ys) > 2 else float("nan")


def analyse_sleep_session(S, rng, log=print, nperm=20):
    out = dict(session=S.name, dataset=S.dataset)
    good, units, lab, areas = select_units(S)
    out.update(n_good=len(good), areas=list(areas), n_units=[int((lab == a).sum()) for a in areas])
    # ---- emergence (needs >= 3 areas)
    if len(areas) >= 3:
        blk = [np.where(lab == a)[0] for a in areas]
        st = {}
        for s in STATES:
            X = S.counts_bouts(units, S.state_bouts(s))
            if X.shape[1] < 2000:
                continue
            Bm = (X > 0).astype(np.int8)
            r = analyse_hierarchy(Bm, lab, areas, rng)
            r["C_brain_net"] = r["C_brain"] - r["C_brain_floor"]
            r["bimodality"] = bimodality(Bm.sum(0).astype(float))
            r["subg_median"] = float(np.median(r["subg"]))
            for k in ("corr_true", "corr_pred"):
                r.pop(k)
            r.update(T=int(Bm.shape[1]), rate=float(X.sum() / (X.size * B)))
            st[s] = r
        out["states"] = st
        sd = wake_sd(S, units, lab, areas)
        tr = []
        for t_on in transitions(S):
            t, y, yb = transition_course(S, units, lab, areas, t_on)
            ok = np.isfinite(y)
            f = logistic_fit(t[ok], y[ok]) if ok.sum() > 8 else None
            af = []
            if f is not None:
                for j, a in enumerate(areas):
                    okb = np.isfinite(yb[:, j])
                    fa = logistic_fit(t[okb], yb[okb, j]) if okb.sum() > 8 else None
                    af.append(dict(area=a, **(fa or {})))
            tr.append(dict(t_on=t_on, t=t.tolist(), lnR=y.tolist(), fit=f, area_fits=af))
        out["transitions"] = dict(wake_sd=sd, items=tr)
        if "wake" in st and "nrem" in st:
            log(f"[G5] {S.name[:34]}: {len(areas)} areas | C wake {st['wake']['C_brain_net']:.3f} "
                f"nrem {st['nrem']['C_brain_net']:.3f} | g2 {st['wake']['g2']:.2f}->{st['nrem']['g2']:.2f} | "
                f"{len(tr)} transitions")
    # ---- time count (all good units)
    if len(good) >= 20:
        tc = time_count_sleep(S, good, rng, nperm=nperm)
        out["time"] = tc
        if tc is not None:
            ctrl = {}
            # rate matched: thin each unit to the lower of its wake / nrem rates
            Xw = S.counts_bouts(good, S.state_bouts("wake"))
            Xn = S.counts_bouts(good, S.state_bouts("nrem"))
            target = np.minimum(Xw.sum(1) / (Xw.shape[1] * B), Xn.sum(1) / (Xn.shape[1] * B))
            ctrl["rate_matched"] = [time_count_sleep(S, good, rng, thin_target=target, nperm=5) for _ in range(2)]
            if len(good) >= 40:
                half = list(rng.choice(good, len(good) // 2, replace=False))
                ctrl["half_units"] = time_count_sleep(S, half, rng, nperm=5)
            ctrl["K6"] = time_count_sleep(S, good, rng, K=6, nperm=5)
            ctrl["K30"] = time_count_sleep(S, good, rng, K=30, nperm=5)
            out["time_controls"] = ctrl
            log(f"[G5] {S.name[:34]}: lnNT " + " ".join(f"{k} {v['lnNT']:.3f}" for k, v in tc.items()))
    return out


# ----------------------------------------------------------------------------- isoflurane time count
def time_count_g4(S, units, rng, K=12, nmax=20, thin_target=None, nperm=20):
    res = {}
    segs = {"wake": S.awake, "iso": S.anaes}
    Xs = {}
    L = int(round(60 / B))
    for nm, seg in segs.items():
        X, _ = S.counts(units, seg[0], seg[1], B)
        n = X.shape[1] // L
        Xs[nm] = [X[:, i * L:(i + 1) * L] for i in range(n)]
    m = min(len(Xs["wake"]), len(Xs["iso"]), nmax)
    allS = np.concatenate([x.sum(0) for v in Xs.values() for x in v])
    edges_q = np.unique(np.quantile(allS, np.linspace(0, 1, 9)[1:-1]))
    for nm, v in Xs.items():
        idx = np.sort(rng.choice(len(v), m, replace=False))
        rows = []
        for i in idx:
            x = v[i]
            if thin_target is not None:
                x = thin_to(x, thin_target, B, rng)
            mi, raw = decode_mi(x, K, rng, nperm)
            H, sig = entropy_measures(x, edges_q)
            rows.append((mi, raw, H, sig, float(x.sum() / (x.size * B))))
        a = np.array(rows)
        res[nm] = dict(n=len(rows), lnNT=float(a[:, 0].mean()), lnNT_sd=float(a[:, 0].std()),
                       I_raw=float(a[:, 1].mean()), H=float(a[:, 2].mean()), sigma=float(a[:, 3].mean()),
                       rate=float(a[:, 4].mean()))
    return res


def analyse_g4_session(path, g4row, rng, log=print, nperm=20):
    S = G4Session(path)
    units, lab, areas = g4_select(S)
    out = dict(session=S.name, dataset="000458", n_units=len(units))
    tc = time_count_g4(S, units, rng, nperm=nperm)
    out["time"] = tc
    Xa, _ = S.counts(units, S.awake[0], S.awake[1], B)
    Xn, _ = S.counts(units, S.anaes[0], S.anaes[1], B)
    target = np.minimum(Xa.sum(1) / (Xa.shape[1] * B), Xn.sum(1) / (Xn.shape[1] * B))
    ctrl = dict(rate_matched=[time_count_g4(S, units, rng, thin_target=target, nperm=5) for _ in range(2)])
    if len(units) >= 40:
        half = list(rng.choice(units, len(units) // 2, replace=False))
        ctrl["half_units"] = time_count_g4(S, half, rng, nperm=5)
    ctrl["K6"] = time_count_g4(S, units, rng, K=6, nperm=5)
    ctrl["K30"] = time_count_g4(S, units, rng, K=30, nperm=5)
    out["time_controls"] = ctrl
    if g4row is not None and "states" in g4row:
        out["C_brain"] = dict(wake=g4row["states"]["awake_50ms"]["C_brain_net"],
                              iso=g4row["states"]["anaes_50ms"]["C_brain_net"])
    log(f"[G5] {S.name}: lnNT awake {tc['wake']['lnNT']:.3f} iso {tc['iso']['lnNT']:.3f}")
    return out


# ----------------------------------------------------------------------------- verdicts
def verdicts(rows):
    from scipy.stats import spearmanr
    sl = [r for r in rows if r["dataset"] != "000458"]
    g4 = [r for r in rows if r["dataset"] == "000458"]
    em = [r for r in sl if "states" in r and "wake" in r["states"] and "nrem" in r["states"]]
    n = len(em)
    w = [r["states"]["wake"] for r in em]
    s = [r["states"]["nrem"] for r in em]
    S1 = sum(b["C_brain_net"] > a["C_brain_net"] for a, b in zip(w, s))
    em_n = [b["C_brain_net"] >= 1 for b in s]
    S2 = n > 0 and sum(em_n) > n / 2 and sum(a["C_brain_net"] < 1 for a in w) > n / 2
    s3 = [b["g2"] < 1 for b, e in zip(s, em_n) if e]
    elig, abrupt, wide = 0, 0, []
    for r in em:
        sd = r["transitions"]["wake_sd"]
        for it in r["transitions"]["items"]:
            f = it["fit"]
            if f is None or not np.isfinite(sd) or not f["b"] > 3 * sd:
                continue
            elig += 1
            if f["rise_10_90"] <= 30 and f["dBIC"] >= 10:
                abrupt += 1
                ts = [a["t0"] for a in it["area_fits"] if "t0" in a and abs(a["b"]) > 3 * sd]
                if ts:
                    q = np.percentile(ts, [25, 75])
                    wide.append(bool(q[1] - q[0] <= 15 and all(abs(x - f["t0"]) <= 30 for x in ts)))
    bi_n = sum(b["bimodality"]["bimodal"] for b in s)
    bi_w = sum(not a["bimodality"]["bimodal"] for a in w)
    P = dict(S1=dict(count=S1, of=n, pass_=n > 0 and S1 >= 0.75 * n),
             S2=dict(emergent_nrem=sum(em_n), not_emergent_wake=sum(a["C_brain_net"] < 1 for a in w), of=n, pass_=bool(S2)),
             S3=dict(g2_below_1=sum(s3), of=len(s3), pass_=bool(s3) and sum(s3) > len(s3) / 2),
             S4=dict(eligible=elig, abrupt=abrupt, pass_=elig > 0 and abrupt > elig / 2),
             S5=dict(brain_wide=sum(wide), of=len(wide), pass_=bool(wide) and sum(wide) > len(wide) / 2),
             S6=dict(bimodal_nrem=bi_n, unimodal_wake=bi_w, of=n, pass_=n > 0 and bi_n > n / 2 and bi_w > n / 2))
    P["sleep_overall"] = ("supported" if all(P[k]["pass_"] for k in ("S2", "S4", "S5", "S6")) else
                          "partly supported" if (P["S4"]["pass_"] or P["S6"]["pass_"]) else "not supported")
    # time count
    tsl = [r for r in sl if r.get("time")]
    t1s = sum(r["time"]["wake"]["lnNT"] > r["time"]["nrem"]["lnNT"] for r in tsl)
    t1g = sum(r["time"]["wake"]["lnNT"] > r["time"]["iso"]["lnNT"] for r in g4)
    P["T1"] = dict(sleep=t1s, of_sleep=len(tsl), iso=t1g, of_iso=len(g4),
                   pass_=len(tsl) > 0 and len(g4) > 0 and t1s >= 0.75 * len(tsl) and t1g >= 0.75 * len(g4))
    rem = [r for r in tsl if "rem" in r["time"]]
    med = {k: float(np.median([r["time"][k]["lnNT"] for r in rem])) for k in STATES} if rem else {}
    P["T2"] = dict(n=len(rem), medians=med, pass_=bool(med) and med["wake"] >= med["rem"] > med["nrem"])
    pts = [(v["lnNT"], v["sigma"], v["H"], v["rate"]) for r in tsl + g4 for v in r["time"].values()]
    a = np.array(pts)
    rho, p = spearmanr(a[:, 0], a[:, 1])
    rhoH, pH = spearmanr(a[:, 0], a[:, 2])
    # partial Spearman controlling for rate: residualise ranks
    from scipy.stats import rankdata
    R = np.column_stack([rankdata(a[:, j]) for j in range(4)])
    Z = np.column_stack([np.ones(len(R)), R[:, 3]])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    e0, e1 = res(R[:, 0]), res(R[:, 1])
    pr = float(np.corrcoef(e0, e1)[0, 1])
    from scipy.stats import t as tdist
    dfree = len(R) - 3
    tt = pr * math.sqrt(dfree / max(1e-12, 1 - pr * pr))
    pp = float(2 * tdist.sf(abs(tt), dfree))
    T3 = rho > 0 and p < 0.05 and pr > 0 and pp < 0.05
    P["T3"] = dict(n_points=len(pts), rho_sigma=float(rho), p_sigma=float(p), partial_rho_rate=pr, partial_p=pp,
                   rho_H=float(rhoH), p_H=float(pH), pass_=bool(T3),
                   verdict="supported" if T3 else ("contradicted" if (rho < 0 and p < 0.05) else "undecided"))
    pairs = []
    for r in em:
        if r.get("time"):
            dc = r["states"]["nrem"]["C_brain_net"] - r["states"]["wake"]["C_brain_net"]
            dn = r["time"]["nrem"]["lnNT"] - r["time"]["wake"]["lnNT"]
            pairs.append(dc * dn < 0)
    for r in g4:
        if "C_brain" in r:
            dc = r["C_brain"]["iso"] - r["C_brain"]["wake"]
            dn = r["time"]["iso"]["lnNT"] - r["time"]["wake"]["lnNT"]
            pairs.append(dc * dn < 0)
    P["T4"] = dict(opposite=sum(pairs), of=len(pairs), pass_=bool(pairs) and sum(pairs) >= 0.75 * len(pairs))
    return P


# ----------------------------------------------------------------------------- run
def _work(kind, path, out, g4json):
    import zlib
    rng = np.random.default_rng(zlib.crc32(os.path.basename(path).encode()))
    if kind == "sleep":
        r = analyse_sleep_session(SleepSession(path), rng)
    else:
        g4row = None
        if g4json and os.path.exists(g4json):
            with open(g4json) as f:
                for x in json.load(f)["sessions"]:
                    if x["session"] == os.path.basename(path)[:-4]:
                        g4row = x
        r = analyse_g4_session(path, g4row, rng)
    with open(os.path.join(out, "sessions", os.path.basename(path)[:-4] + ".json"), "w") as f:
        json.dump(r, f, default=float)


def run(cache, g4cache, out="sleep_time", workers=4, g4json="docs/results/G4_brain_onset.json", log=print):
    import glob
    import subprocess
    import sys
    os.makedirs(os.path.join(out, "sessions"), exist_ok=True)
    t0 = time.time()
    from .sleep_data import fetch
    from .brain_onset import fetch_all
    jobs = [("sleep", p) for p in fetch(cache, log)] + [("g4", p) for p in sorted(fetch_all(g4cache, log).values())]
    todo = [(k, p) for k, p in jobs if not os.path.exists(os.path.join(out, "sessions", os.path.basename(p)[:-4] + ".json"))]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    running = []
    while todo or running:
        while todo and len(running) < workers:
            k, p = todo.pop(0)
            running.append(subprocess.Popen([sys.executable, "-m", "nprime.sleep_time", k, p, out, g4json], env=env))
        time.sleep(2)
        running = [pr for pr in running if pr.poll() is None]
    rows = []
    for k, p in jobs:
        pj = os.path.join(out, "sessions", os.path.basename(p)[:-4] + ".json")
        if os.path.exists(pj):
            with open(pj) as f:
                rows.append(json.load(f))
    res = dict(study="G5 sleep emergence and brain time count", prereg="docs/research/SLEEP_TIME_PREREG.md",
               datasets=["DANDI:000061", "DANDI:001695", "DANDI:000458"], sessions=rows,
               verdicts=verdicts(rows), seconds=time.time() - t0)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, default=float)
    return res


if __name__ == "__main__":
    import sys
    _work(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
