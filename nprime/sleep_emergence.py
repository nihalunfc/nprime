"""Study SE1: brain-wide order in natural sleep across thalamus and neocortex (DANDI:000056,
000041; S7 also on the G5 sets 000061/001695), and cells to tissue in developing cortical
cultures (DANDI:002020).

Pre-registration: docs/research/SLEEP_EMERGENCE_PREREG.md. Results: docs/research/SLEEP_EMERGENCE.md.

    nprime sleep-emergence --cache DIR [--g5cache DIR] [--out DIR]
"""
import collections
import datetime
import glob
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

from .brain_onset import bimodality, brain_C, logistic_fit, thin_to
from .emergence_hierarchy import analyse_hierarchy
from .sleep_time import SleepSession, transition_course, transitions, wake_sd

B = 0.05
MIN_RATE = 0.1
STATES = ("wake", "nrem", "rem")
PART_RULE = {"000056": (8, 2), "000041": (5, 3), "000061": (20, 3), "001695": (20, 3)}
FRACS = (0.25, 0.5, 0.75, 1.0)


# ----------------------------------------------------------------------------- shared helpers
def counts_bouts(S, units, bouts, b=B):
    Xs = []
    for s, e in bouts:
        edges = np.arange(s, e - b + 1e-9, b)
        if len(edges) < 2:
            continue
        Xs.append(np.array([np.histogram(S.spikes[i], edges)[0] for i in units], np.int32))
    return np.concatenate(Xs, 1) if Xs else np.zeros((len(units), 0), np.int32)


def is_part(a):
    return a not in ("unknown", "", "?") and "/" not in a


def select_parts(S, ds):
    min_units, min_parts = PART_RULE[ds]
    dur = {st: sum(e - s for s, e in S.state_bouts(st)) for st in ("wake", "nrem")}
    good = []
    for i, sp in enumerate(S.spikes):
        ok = True
        for st in ("wake", "nrem"):
            n = sum(int(((sp >= s) & (sp < e)).sum()) for s, e in S.state_bouts(st))
            ok &= dur[st] > 0 and n / dur[st] >= MIN_RATE
        if ok:
            good.append(i)
    cnt = collections.Counter(S.area[good])
    parts = sorted([a for a, c in cnt.items() if c >= min_units and is_part(a)], key=lambda a: -cnt[a])
    units = [i for i in good if S.area[i] in parts]
    return units, np.array(S.area[units]), parts, min_parts


def hier_stats(Bm, lab, parts, rng):
    r = analyse_hierarchy(Bm, lab, parts, rng)
    r["C_brain_net"] = r["C_brain"] - r["C_brain_floor"]
    r["C_within_net"] = [a - f for a, f in zip(r["C_area"], r["C_area_floor"])]
    r["bimodality"] = bimodality(Bm.sum(0).astype(float))
    r["subg_median"] = float(np.median(r["subg"]))
    r.pop("corr_true"), r.pop("corr_pred")
    return r


def grade_fit(Bm, lab, parts, rng, reps=5):
    """S7: C_brain on equal-fraction subsamples of every part; fit C = a + k N."""
    blk = [np.where(lab == a)[0] for a in parts]
    pts = []
    for f in FRACS:
        for rep in range(1 if f == 1.0 else reps):
            sub = [ix if f == 1.0 else rng.choice(ix, max(2, int(round(f * len(ix)))), replace=False) for ix in blk]
            C, _ = brain_C(Bm, sub, rng)
            pts.append((int(sum(len(s) for s in sub)), float(C)))
    a = np.array(pts, float)
    k, c0 = np.polyfit(a[:, 0], a[:, 1], 1)
    N1 = (1 - c0) / k if k > 0 else float("inf")
    return dict(points=pts, a=float(c0), k=float(k), N1=float(N1))


# ----------------------------------------------------------------------------- part A: sleep
def analyse_sleep(path, rng, log=print, s7_only=False):
    S = SleepSession(path)
    ds = S.name.split("_")[0]
    units, lab, parts, min_parts = select_parts(S, ds)
    out = dict(session=S.name, dataset=ds, parts=list(parts), n_units=[int((lab == a).sum()) for a in parts])
    if len(parts) < min_parts:
        out["skipped"] = f"{len(parts)} parts"
        return out
    blk = [np.where(lab == a)[0] for a in parts]
    st, grade = {}, {}
    for s in STATES:
        X = counts_bouts(S, units, S.state_bouts(s))
        if X.shape[1] < 2000:
            continue
        Bm = (X > 0).astype(np.int8)
        if s in ("wake", "nrem"):
            grade[s] = grade_fit(Bm, lab, parts, rng)
        if s7_only:
            continue
        r = hier_stats(Bm, lab, parts, rng)
        r.update(T=int(Bm.shape[1]), rate=float(X.sum() / (X.size * B)))
        st[s] = r
    out["grade"] = grade
    if s7_only:
        return out
    out["states"] = st
    # transitions
    sd = wake_sd(S, units, lab, parts)
    tr = []
    for t_on in transitions(S):
        t, y, yb = transition_course(S, units, lab, parts, t_on)
        ok = np.isfinite(y)
        f = logistic_fit(t[ok], y[ok]) if ok.sum() > 8 else None
        af = []
        if f is not None:
            for j, a in enumerate(parts):
                okb = np.isfinite(yb[:, j])
                fa = logistic_fit(t[okb], yb[okb, j]) if okb.sum() > 8 else None
                af.append(dict(area=a, **(fa or {})))
        tr.append(dict(t_on=t_on, t=t.tolist(), lnR=y.tolist(), fit=f, area_fits=af))
    out["transitions"] = dict(wake_sd=sd, items=tr)
    # controls: rate-matched NREM, bin width
    if "wake" in st and "nrem" in st:
        Xw = counts_bouts(S, units, S.state_bouts("wake"))
        Xn = counts_bouts(S, units, S.state_bouts("nrem"))
        target = Xw.sum(1) / (Xw.shape[1] * B)
        out["ctrl_rate"] = [float(brain_C((thin_to(Xn, target, B, rng) > 0).astype(np.int8), blk, rng)[0])
                            for _ in range(2)]
        cb = {}
        for bw in (0.02, 0.1):
            cb[str(bw)] = {s: float(brain_C((counts_bouts(S, units, S.state_bouts(s), bw) > 0).astype(np.int8),
                                            blk, rng)[0]) for s in ("wake", "nrem")}
        out["ctrl_bin"] = cb
        log(f"[SE1] {S.name[:40]}: {len(parts)} parts {out['n_units']} | C wake {st['wake']['C_brain_net']:.3f} "
            f"nrem {st['nrem']['C_brain_net']:.3f} | g2 {st['wake']['g2']:.2f}->{st['nrem']['g2']:.2f} | "
            f"k {grade['wake']['k']:.2e}->{grade['nrem']['k']:.2e} | {len(tr)} tr")
    return out


# ----------------------------------------------------------------------------- part B: cultures
def _day(name):
    d = name.split("-")[-1].split("_")[0]
    return datetime.date(2000 + int(d[:2]), int(d[2:4]), int(d[4:6]))


def culture_matrix(z, b=B, grid=3, seed=0, thin=None):
    ch, t = z["ch"], z["t"]
    T = float(t.max())
    pos = {int(c): (float(x), float(y)) for c, x, y in zip(z["map_ch"], z["map_x"], z["map_y"])}
    cnt = collections.Counter(ch.tolist())
    elig = sorted([c for c, n in cnt.items() if n / T >= MIN_RATE and c in pos])
    if len(elig) < 30:
        return None
    xy = np.array([pos[c] for c in elig])
    lo, hi = xy.min(0), xy.max(0) + 1e-6
    ij = np.floor((xy - lo) / (hi - lo) * grid).astype(int)
    tile = ij[:, 0] * grid + ij[:, 1]
    rng = np.random.default_rng(seed)
    keep, lab = [], []
    for k in range(grid * grid):
        ix = np.where(tile == k)[0]
        if len(ix) < 10:
            continue
        if len(ix) > 40:
            ix = np.sort(rng.choice(ix, 40, replace=False))
        keep += [elig[i] for i in ix]
        lab += [f"t{k}"] * len(ix)
    lab = np.array(lab)
    parts = sorted(set(lab), key=lambda a: int(a[1:]))
    nb = int(T / b)
    order = np.argsort(ch, kind="stable")
    chs, ts = ch[order], t[order]
    X = np.zeros((len(keep), nb), np.int32)
    for j, c in enumerate(keep):
        a, e = np.searchsorted(chs, c, "left"), np.searchsorted(chs, c, "right")
        X[j] = np.bincount(np.minimum((ts[a:e] / b).astype(int), nb - 1), minlength=nb)[:nb]
    if thin is not None:
        tgt = np.array([thin.get(pos[c], np.inf) for c in keep])
        X = thin_to(X, tgt, b, rng)
    return X, lab, parts, [pos[c] for c in keep], T


def analyse_culture_rec(path, log=print):
    name = os.path.basename(path)[:-4]
    z = np.load(path)
    rng = np.random.default_rng(11)
    m = culture_matrix(z)
    out = dict(rec=name, culture=name.split("_")[1].split("-")[1], date=str(_day(name)))
    if m is None:
        out["skipped"] = "fewer than 30 eligible electrodes"
        return out
    X, lab, parts, pos, T = m
    out.update(duration=T, n_parts=len(parts), n_units=int(len(lab)), rate=float(X.sum() / (X.size * B)))
    if len(parts) < 3:
        out["skipped"] = f"{len(parts)} tiles"
        return out
    Bm = (X > 0).astype(np.int8)
    r = hier_stats(Bm, lab, parts, rng)
    out["tissue"] = r
    blk = [np.where(lab == a)[0] for a in parts]
    out["ctrl_bin"] = {}
    for bw in (0.02, 0.1):
        mm = culture_matrix(z, b=bw)
        out["ctrl_bin"][str(bw)] = float(brain_C((mm[0] > 0).astype(np.int8), [np.where(mm[1] == a)[0] for a in mm[2]], rng)[0])
    m2 = culture_matrix(z, grid=2)
    if m2 is not None and len(m2[2]) >= 3:
        r2 = analyse_hierarchy((m2[0] > 0).astype(np.int8), m2[1], m2[2], rng)
        out["grid2"] = dict(C_tissue=r2["C_brain"] - r2["C_brain_floor"],
                            C_within=[a - f for a, f in zip(r2["C_area"], r2["C_area_floor"])], n_parts=len(m2[2]))
    # electrode rates by position (for the last-day rate control)
    out["_rates"] = [[p[0], p[1], float(X[j].sum() / T)] for j, p in enumerate(pos)]
    log(f"[SE1] {name}: {len(parts)} tiles {len(lab)} el | C_tissue {r['C_brain_net']:.3f} "
        f"within med {np.median(r['C_within_net']):.3f} | g2 {r['g2']:.2f} amp {r['amplification']} r {r['r']:.2f}")
    return out


def culture_rate_control(paths_by_culture, recs, rng):
    """Last analysable day with each electrode thinned to its first-day rate (where lower)."""
    out = {}
    for cul, ps in paths_by_culture.items():
        rs = [r for r in recs if r["culture"] == cul and "tissue" in r]
        if len(rs) < 2:
            continue
        rs = sorted(rs, key=lambda r: r["date"])
        first = {(x, y): v for x, y, v in rs[0]["_rates"]}
        last_path = [p for p in ps if os.path.basename(p)[:-4] == rs[-1]["rec"]][0]
        z = np.load(last_path)
        vals = []
        for rep in range(2):
            m = culture_matrix(z, thin=first, seed=0)
            X, lab, parts = m[0], m[1], m[2]
            vals.append(float(brain_C((X > 0).astype(np.int8), [np.where(lab == a)[0] for a in parts],
                                      np.random.default_rng(100 + rep))[0]))
        out[cul] = dict(rec=rs[-1]["rec"], C_tissue_rate_matched=vals)
    return out


# ----------------------------------------------------------------------------- verdicts
def sleep_verdicts(rows, label):
    em = [r for r in rows if "states" in r and "wake" in r["states"] and "nrem" in r["states"]]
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
    P = dict(label=label, n_sessions=n,
             S1=dict(count=S1, of=n, pass_=n > 0 and S1 >= 0.75 * n),
             S2=dict(emergent_nrem=sum(em_n), not_emergent_wake=sum(a["C_brain_net"] < 1 for a in w), of=n,
                     pass_=bool(S2), median_wake=float(np.median([a["C_brain_net"] for a in w])) if n else None,
                     median_nrem=float(np.median([b["C_brain_net"] for b in s])) if n else None,
                     max_nrem=float(max([b["C_brain_net"] for b in s])) if n else None),
             S3=dict(g2_below_1=sum(s3), of=len(s3), pass_=bool(s3) and sum(s3) > len(s3) / 2),
             S4=dict(eligible=elig, abrupt=abrupt, transitions=sum(len(r["transitions"]["items"]) for r in em),
                     pass_=elig > 0 and abrupt > elig / 2),
             S5=dict(brain_wide=sum(wide), of=len(wide), pass_=bool(wide) and sum(wide) > len(wide) / 2),
             S6=dict(bimodal_nrem=bi_n, unimodal_wake=bi_w, of=n, pass_=n > 0 and bi_n > n / 2 and bi_w > n / 2))
    P.update(s7_verdict([r for r in rows if r.get("grade")]))
    P["overall"] = ("supported" if all(P[k]["pass_"] for k in ("S2", "S4", "S5", "S6")) else
                    "partly supported" if (P["S4"]["pass_"] or P["S6"]["pass_"] or P["S7b"]["pass_"]) else
                    "not supported")
    return P


def s7_verdict(rows):
    g = [r["grade"] for r in rows if "wake" in r["grade"] and "nrem" in r["grade"]]
    n = len(g)
    a = sum(x["nrem"]["k"] > x["wake"]["k"] for x in g)
    b = sum(x["nrem"]["N1"] <= 1000 for x in g)
    return dict(S7a=dict(count=a, of=n, pass_=n > 0 and a >= 0.75 * n),
                S7b=dict(count=b, of=n, pass_=n > 0 and b > n / 2,
                         median_N1_nrem=float(np.median([x["nrem"]["N1"] for x in g])) if n else None,
                         median_N1_wake=float(np.median([x["wake"]["N1"] for x in g])) if n else None))


def culture_verdicts(recs, rate_ctrl):
    from scipy.stats import spearmanr
    ok = [r for r in recs if "tissue" in r]
    by = collections.defaultdict(list)
    for r in ok:
        by[r["culture"]].append(r)
    cult = {}
    for c, rs in by.items():
        rs = sorted(rs, key=lambda r: r["date"])
        d0 = datetime.date.fromisoformat(rs[0]["date"])
        days = [(datetime.date.fromisoformat(r["date"]) - d0).days for r in rs]
        C = [r["tissue"]["C_brain_net"] for r in rs]
        W = [float(np.median(r["tissue"]["C_within_net"])) for r in rs]
        cross = [d for d, x in zip(days, C) if x >= 1]
        wcross = [d for d, x in zip(days, W) if x >= 1]
        imax = int(np.argmax(C))
        rise = C[imax] - C[0]
        jumps = [C[i + 1] - C[i] for i in range(imax)] if imax > 0 else []
        cult[c] = dict(days=days, C_tissue=C, C_within_median=W, first=C[0] < 1, last=C[-1] >= 1,
                       crosses=bool(cross), first_cross_day=cross[0] if cross else None,
                       first_within_day=wcross[0] if wcross else None,
                       step_share=(max(jumps) / rise) if jumps and rise > 0 else None,
                       g2=[r["tissue"]["g2"] for r in rs], r=[r["tissue"]["r"] for r in rs])
    n = len(cult)
    B1 = sum(v["last"] for v in cult.values()) > n / 2 and sum(v["first"] for v in cult.values()) > n / 2
    cr = [v for v in cult.values() if v["crosses"]]
    b2 = [v["step_share"] is not None and v["step_share"] >= 0.5 for v in cr]
    b3 = [v["first_within_day"] is not None and v["first_within_day"] <= v["first_cross_day"] for v in cr]
    em = [r for r in ok if r["tissue"]["C_brain_net"] >= 1]
    b4 = [r["tissue"]["r"] >= 0.8 for r in em]
    amp = [(r["tissue"]["amplification"], float(np.median(r["tissue"]["C_within_net"]))) for r in ok
           if r["tissue"]["amplification"] is not None]
    rho, p = spearmanr([a for a, _ in amp], [b for _, b in amp]) if len(amp) > 3 else (float("nan"), 1.0)
    b6 = [r["tissue"]["bimodality"]["bimodal"] for r in em]
    # grid 2x2 control of B1/B3
    g2c = {}
    for c, rs in by.items():
        rs = sorted([r for r in rs if "grid2" in r], key=lambda r: r["date"])
        if rs:
            g2c[c] = dict(first=rs[0]["grid2"]["C_tissue"], last=rs[-1]["grid2"]["C_tissue"])
    P = dict(n_cultures=n, n_recordings=len(ok), cultures=cult,
             B1=dict(last_emergent=sum(v["last"] for v in cult.values()), first_not=sum(v["first"] for v in cult.values()),
                     of=n, pass_=bool(B1)),
             B2=dict(one_step=sum(b2), of=len(cr), pass_=bool(cr) and sum(b2) > len(cr) / 2),
             B3=dict(inside_out=sum(b3), of=len(cr), pass_=bool(cr) and sum(b3) > len(cr) / 2),
             B4=dict(r_ge_08=sum(b4), of=len(b4), pass_=bool(b4) and sum(b4) > len(b4) / 2,
                     median_r=float(np.median([r["tissue"]["r"] for r in em])) if em else None),
             B5=dict(rho=float(rho), p=float(p), n=len(amp), pass_=bool(rho > 0 and p < 0.05)),
             B6=dict(bimodal=sum(b6), of=len(b6), pass_=bool(b6) and sum(b6) > len(b6) / 2),
             ctrl_rate=rate_ctrl, ctrl_grid2=g2c)
    P["overall"] = ("supported" if P["B1"]["pass_"] and P["B2"]["pass_"] and P["B3"]["pass_"] else
                    "partly supported" if P["B1"]["pass_"] and (P["B2"]["pass_"] or P["B3"]["pass_"]) else
                    "not supported")
    return P


# ----------------------------------------------------------------------------- run
def _sleep_work(args):
    path, s7_only = args
    rng = np.random.default_rng(7)
    try:
        return analyse_sleep(path, rng, s7_only=s7_only)
    except Exception as ex:
        return dict(session=os.path.basename(path), error=repr(ex))


def _cult_work(path):
    try:
        return analyse_culture_rec(path)
    except Exception as ex:
        return dict(rec=os.path.basename(path), error=repr(ex))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def run(cache, g5cache=None, out="docs/results/SE1_sleep_emergence.json", workers=4, parts=("sleep", "culture", "g5"),
        log=print):
    t0 = time.time()
    res = dict(prereg="docs/research/SLEEP_EMERGENCE_PREREG.md", started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    with Pool(workers) as pool:
        if "culture" in parts:
            cp = sorted(glob.glob(os.path.join(cache, "002020_*.npz")))
            recs = []
            for r in pool.imap_unordered(_cult_work, cp):
                recs.append(r)
                if "error" in r:
                    log(f"[SE1] {r['rec']}: {r['error']}")
            by = collections.defaultdict(list)
            for p in cp:
                by[os.path.basename(p).split("_")[1].split("-")[1]].append(p)
            rc = culture_rate_control(by, recs, np.random.default_rng(5))
            res["culture_verdicts"] = culture_verdicts(recs, rc)
            for r in recs:
                r.pop("_rates", None)
            res["culture_recordings"] = sorted(recs, key=lambda r: r["rec"])
            log(f"[SE1] cultures: {res['culture_verdicts']['overall']} ({time.time() - t0:.0f} s)")
        if "sleep" in parts:
            sp = sorted(glob.glob(os.path.join(cache, "000056_*.npz")) + glob.glob(os.path.join(cache, "000041_*.npz")))
            rows = list(pool.imap_unordered(_sleep_work, [(p, False) for p in sp]))
            for r in rows:
                if "error" in r:
                    log(f"[SE1] {r['session']}: {r['error']}")
            res["sleep_sessions"] = sorted(rows, key=lambda r: r["session"])
            res["sleep_verdicts"] = {
                "000056": sleep_verdicts([r for r in rows if r.get("dataset") == "000056"], "thalamus + cortex (000056)"),
                "000041": sleep_verdicts([r for r in rows if r.get("dataset") == "000041"], "frontal cortex shanks (000041)"),
                "pooled": sleep_verdicts([r for r in rows if "dataset" in r], "pooled")}
            log(f"[SE1] sleep: {res['sleep_verdicts']['pooled']['overall']} ({time.time() - t0:.0f} s)")
        if "g5" in parts and g5cache:
            gp = sorted(glob.glob(os.path.join(g5cache, "000061_*.npz")) + glob.glob(os.path.join(g5cache, "001695_*.npz")))
            rows = list(pool.imap_unordered(_sleep_work, [(p, True) for p in gp]))
            res["g5_s7_sessions"] = sorted([r for r in rows if "dataset" in r], key=lambda r: r["session"])
            res["g5_s7_verdict"] = s7_verdict([r for r in rows if r.get("grade")])
    res["runtime_s"] = time.time() - t0
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=_json_default)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--g5cache")
    ap.add_argument("--out", default="docs/results/SE1_sleep_emergence.json")
    ap.add_argument("--parts", default="sleep,culture,g5")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.cache, a.g5cache, a.out, a.workers, tuple(a.parts.split(",")))
