"""Double-check of studies PR, NR, QD1 with code independent of the original modules.
python -m nprime.time_routes_check --data /path/to/equilibrium-clock-public/data --out docs/results"""
import argparse, json, math, os
import numpy as np


def H(p):
    p = p[p > 0]; return float(-(p * np.log(p)).sum())


def mi_joint(J):
    """I(A;B) from a joint table."""
    return H(J.sum(1)) + H(J.sum(0)) - H(J.ravel())


def pr_check(rng, n=300):
    """Window counts from the joint (tau, X) table built by brute force; checks rise <= V and rise <= H."""
    worst = dict(v=0, h=0, n_rise=0)
    for _ in range(n):
        d = int(rng.integers(2, 6)); o = int(rng.integers(2, 4)); W = 6
        P = rng.dirichlet(np.full(d, 0.4), size=d); B = rng.dirichlet(np.full(o, 0.5), size=d)
        p = rng.dirichlet(np.full(d, 0.3)); hist = [p]
        for _ in range(30): hist.append(hist[-1] @ P)
        hist = np.array(hist)
        def cnt(s, readout):
            J = np.array([hist[s + k] @ readout for k in range(W + 1)]) / (W + 1)
            return mi_joint(J)
        for s in range(30 - W - 1):
            cy0, cy1 = cnt(s, B), cnt(s + 1, B); cx0 = cnt(s, np.eye(d))
            Hs = cx0 - cy0
            # V via joint (tau, y, y')
            Jt = np.array([np.einsum('i,ij,ia,jb->ab', hist[s + k], P, B, B) for k in range(W + 1)]) / (W + 1)
            # I(tau; Y'|Y) = sum_y p(y) I(tau;Y'|Y=y)
            V = 0.0
            for y in range(o):
                Jy = Jt[:, y, :]; py = Jy.sum()
                if py > 0: V += py * mi_joint(Jy / py)
            rise = cy1 - cy0
            if rise > 1e-12:
                worst["n_rise"] += 1
                worst["v"] = max(worst["v"], rise - V); worst["h"] = max(worst["h"], rise - Hs)
    return dict(cases=n, rise_steps=worst["n_rise"], max_rise_minus_V=worst["v"], max_rise_minus_H=worst["h"],
                pass_=worst["v"] <= 1e-10 and worst["h"] <= 1e-10)


def nr1_check(rng, n=2000):
    """Random channels p(x|m) and random (bad) decoders: bound must never exceed exact ln N_T."""
    viol = 0; tight = 0.0
    for _ in range(n):
        M = int(rng.integers(2, 40)); k = int(rng.integers(2, 30))
        P = rng.dirichlet(np.full(k, float(rng.choice([0.05, 0.3, 2]))), size=M)
        lnNT = mi_joint(P / M)
        mhat = rng.uniform(-5, M + 5, k)
        mse = float(((mhat[None, :] - np.arange(M)[:, None]) ** 2 * P).sum() / M)
        lb = math.log(M) - 0.5 * math.log(2 * math.pi * math.e * (mse + 1 / 12))
        if lb > lnNT + 1e-12: viol += 1
        tight = max(tight, lb - lnNT)
    return dict(cases=n, violations=viol, max_lb_minus_exact=tight)


def qd_check(data):
    """Net counter from the authors' own tick lists (not our link flux), T = 60 s."""
    out = []
    for b in sorted(os.listdir(data)):
        p = os.path.join(data, b)
        if not os.path.isdir(p): continue
        for i in sorted(os.listdir(p)):
            k = os.path.join(p, i, "B-V-K3")
            if not os.path.isdir(k): continue
            tt = np.load(os.path.join(k, "time.npy")); lr = np.load(os.path.join(k, "lr_t.npy")); rl = np.load(os.path.join(k, "rl_t.npy"))
            dt = (tt[-1] - tt[0]) / (len(tt) - 1); grid = tt - tt[0]
            K = np.searchsorted(np.sort(lr), grid, side="right") - np.searchsorted(np.sort(rl), grid, side="right")
            nT = int(round(60 / dt)); lags = np.unique(np.round(np.arange(1, 61) * nT / 60).astype(int))
            incs = [K[l:] - K[:-l] for l in lags]
            lo = min(v.min() for v in incs); hi = max(v.max() for v in incs)
            C = np.array([np.bincount(v - lo, minlength=hi - lo + 1) for v in incs], float)
            J = C / C.sum(1, keepdims=True) / len(lags)
            out.append(dict(bias=b, id=i, NT_ticklist=math.exp(mi_joint(J))))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out", default="docs/results")
    a = ap.parse_args(); rng = np.random.default_rng(99)
    R = dict(PR=pr_check(rng), NR1=nr1_check(rng))
    if a.data:
        Q = json.load(open(os.path.join(a.out, "QD1_qdot_clock.json")))
        ours = {r["id"]: r["T60"]["K"]["NT_data"] for r in Q["rows"]}
        ql = qd_check(a.data)
        for r in ql: r["NT_linkflux"] = ours.get(r["id"])
        rat = [r["NT_ticklist"] / r["NT_linkflux"] for r in ql]
        R["QD1_ticklist_vs_linkflux_T60"] = dict(n=len(ql), ratio_min=min(rat), ratio_max=max(rat), rows=ql)
        Q5 = [r for r in Q["rows"]]
        R["QD1_relaxation_bound_recheck"] = dict(max_lnNT=max(r["T60"]["R"]["lnNT_data"] for r in Q5),
                                                min_bound=min(r["T60"]["R"]["bound_D0"] for r in Q5))
    json.dump(R, open(os.path.join(a.out, "RC_routes_check.json"), "w"), indent=1)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v) for k, v in R.items()}, indent=1))
