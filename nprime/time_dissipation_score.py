"""Score Study TD hypotheses on a set of points (session x state)."""
import itertools
import math

import numpy as np
from scipy.stats import binomtest, spearmanr

TAUS = (0.05, 0.25, 1.0, 5.0)


def points_from(rows, lnnt):
    """rows: per-session TD json; lnnt: {(session, state): lnNT}. Returns list of dicts."""
    pts = []
    for r in rows:
        for st, v in r["states"].items():
            key = (r["session"], st)
            if key in lnnt:
                pts.append(dict(session=r["session"], state=st, lnNT=lnnt[key], **v))
    return pts


def rho(pts, key):
    a = np.array([(p["lnNT"], p.get(key, np.nan)) for p in pts], float)
    a = a[np.isfinite(a).all(1)]
    if len(a) < 5:
        return dict(rho=float("nan"), p=float("nan"), n=len(a))
    r, pv = spearmanr(a[:, 0], a[:, 1])
    return dict(rho=float(r), p=float(pv), n=int(len(a)))


def within(pts, key):
    by = {}
    for p in pts:
        by.setdefault(p["session"], []).append(p)
    same = tot = 0
    for ps in by.values():
        for a, b in itertools.combinations(ps, 2):
            x, y = b["lnNT"] - a["lnNT"], b.get(key, np.nan) - a.get(key, np.nan)
            if np.isfinite(x) and np.isfinite(y) and x != 0 and y != 0:
                tot += 1
                same += (x > 0) == (y > 0)
    p = binomtest(same, tot, 0.5, alternative="greater").pvalue if tot else float("nan")
    return dict(same=same, of=tot, p=float(p))


def score(pts, est="E1", k=5):
    out = {}
    out["H0_E0"] = rho(pts, "E0")
    out["H0"] = out["H0_E0"]["rho"] < 0 and out["H0_E0"]["p"] < 0.05
    for t in TAUS:
        for kk in (1, 5, 10):
            out[f"rho_{est}_k{kk}_t{t}"] = rho(pts, f"{est}_k{kk}_t{t}")
            out[f"within_{est}_k{kk}_t{t}"] = within(pts, f"{est}_k{kk}_t{t}")
    a5 = out[f"rho_{est}_k{k}_t5.0"]
    w5 = out[f"within_{est}_k{k}_t5.0"]
    out["H1"] = bool(a5["rho"] > 0 and a5["p"] < 0.05 and w5["of"] and w5["same"] > w5["of"] / 2 and w5["p"] < 0.05)
    f = out[f"rho_{est}_k{k}_t0.05"]
    out["H2"] = bool(f["rho"] < 0 and f["p"] < 0.05)
    out["H3"] = bool(out[f"rho_{est}_k5_t0.05"]["rho"] < 0 and out[f"rho_{est}_k10_t0.05"]["rho"] < 0)
    seq = [out[f"rho_{est}_k{k}_t{t}"]["rho"] for t in TAUS]
    out["H4_seq"] = seq
    out["H4"] = bool(all(np.isfinite(seq)) and all(b > a for a, b in zip(seq, seq[1:])))
    out["H5_rate"] = rho(pts, "rate")
    out["H5"] = out["H5_rate"]["rho"] > 0 and out["H5_rate"]["p"] < 0.05
    out["f_slow"] = rho(pts, "f_slow")
    out["robust_negative_5s"] = bool(a5["rho"] < 0 and a5["p"] < 0.05)
    return out


def fresh_points(rows, ratekey="rate"):
    pts = []
    for r in rows:
        if not r.get("time") or not r.get("states"):
            continue
        for st, v in r["time"].items():
            if st in r["states"]:
                d = dict(session=r["session"], state=st, lnNT=v["lnNT"], **r["states"][st])
                pts.append(d)
    return pts


def score_fresh(pts, taus, fast, slow, mid, nrem=("nrem",), wake="wake", energy="rate"):
    o = {"n_points": len(pts), "n_sessions": len({p["session"] for p in pts})}
    for t in taus:
        for est in ("E1", "E1cv"):
            o[f"rho_{est}_t{t}"] = rho(pts, f"{est}_k5_t{t}")
            o[f"within_{est}_t{t}"] = within(pts, f"{est}_k5_t{t}")
    a5, w5 = o[f"rho_E1_t{slow}"], o[f"within_E1_t{slow}"]
    o["H1"] = bool(a5["rho"] > 0 and a5["p"] < 0.05 and w5["of"] and w5["same"] > w5["of"] / 2 and w5["p"] < 0.05)
    f = o[f"rho_E1_t{fast}"]
    o["H2"] = bool(f["rho"] < 0 and f["p"] < 0.05)
    o["robust_negative_5s"] = bool(a5["rho"] < 0 and a5["p"] < 0.05)
    o["H5"] = rho(pts, energy)
    w = within(pts, energy)
    o["H6"] = dict(w, pass_=bool(w["of"] and w["same"] >= 0.75 * w["of"] and w["p"] < 0.05))
    # H7: per session, NREM-like more irreversible than wake at mid tau (E1cv) and lower lnNT
    by = {}
    for p in pts:
        by.setdefault(p["session"], {})[p["state"]] = p
    ok = tot = 0
    for s, d in by.items():
        if wake in d and any(n in d for n in nrem):
            for n in nrem:
                if n in d:
                    tot += 1
                    ok += (d[n][f"E1cv_k5_t{mid}"] > d[wake][f"E1cv_k5_t{mid}"]) and (d[n]["lnNT"] < d[wake]["lnNT"])
    o["H7"] = dict(ok=ok, of=tot, pass_=bool(tot and ok >= 0.75 * tot))
    w = within(pts, f"E1cv_k5_t{mid}")
    opp = w["of"] - w["same"]
    from scipy.stats import binomtest
    o["H8"] = dict(opposite=opp, of=w["of"], p=float(binomtest(opp, w["of"], 0.5, alternative="greater").pvalue) if w["of"] else float("nan"),
                   pass_=bool(w["of"] and opp > w["of"] / 2))
    return o
