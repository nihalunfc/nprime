"""Study TD: does the brain's time count track entropy production? Estimators, theory checks, data runs.

Pre-registration: docs/research/TIME_DISSIPATION_PREREG.md.

Estimators of time-irreversibility (entropy production lower bounds of a coarse-grained signal):
    E0  plug-in KL of (S_t, S_t+1) vs (S_t+1, S_t), S = population total cut in 8 quantile levels
        (the G5 estimator, here pooled over all scored time of a state);
    E1  Gaussian KL of the joint of (y_t, y_t+lag) vs its time reverse, y = top-k principal
        components at bin width tau, cross-validated (product of two independent halves);
    E2  held-out Donsker-Varadhan lower bound with the Gaussian log-ratio fitted on the other half.

    python -m nprime.time_dissipation theory --out DIR      (synthetic checks, ~5 min)
"""
import json
import math
import os
import time

import numpy as np

B = 0.05
TAUS = (0.05, 0.25, 1.0, 5.0)


# ----------------------------------------------------------------------------- estimators
def _pairs(segs, lag):
    """segs: list of (k x n) arrays. Returns X, Y (k x m) with Y = X shifted by lag, within segments,
    and the segment-parity half label (alternating halves by segment chunks of 20 pairs)."""
    xs, ys = [], []
    for s in segs:
        if s.shape[1] > lag:
            xs.append(s[:, :-lag])
            ys.append(s[:, lag:])
    if not xs:
        return None, None, None
    X, Y = np.concatenate(xs, 1), np.concatenate(ys, 1)
    half = (np.arange(X.shape[1]) // 20) % 2
    return X, Y, half


def _covs(X, Y, mu):
    Xc, Yc = X - mu[:, None], Y - mu[:, None]
    n = X.shape[1]
    C0 = 0.5 * (Xc @ Xc.T + Yc @ Yc.T) / n
    Cl = Xc @ Yc.T / n
    return C0, Cl


def _sig(C0, Cl):
    k = C0.shape[0]
    S = 0.5 * (Cl + Cl.T)
    A = 0.5 * (Cl - Cl.T)
    Sig = np.block([[C0, S], [S.T, C0]])
    D = np.block([[np.zeros((k, k)), A], [A.T, np.zeros((k, k))]])
    return Sig, D


def gauss_irrev(segs, lag=1, ridge=1e-6):
    """Gaussian time-irreversibility of the pair (y_t, y_t+lag), nats per pair.
    Returns dict(plugin, cv, dv): plug-in KL (biased up), cross-validated quadratic estimate
    (unbiased to second order), held-out Donsker-Varadhan lower bound."""
    X, Y, half = _pairs(segs, lag)
    if X is None or X.shape[1] < 4 * X.shape[0] + 10:
        return dict(plugin=float("nan"), cv=float("nan"), dv=float("nan"), n=0)
    k = X.shape[0]
    mu = 0.5 * (X.mean(1) + Y.mean(1))
    C0, Cl = _covs(X, Y, mu)
    C0 = C0 + ridge * np.trace(C0) / k * np.eye(k)
    Sig, D = _sig(C0, Cl)
    Sf, Sr = Sig + D, Sig - D
    try:
        plugin = 0.5 * (np.trace(np.linalg.solve(Sr, Sf)) - 2 * k)
    except np.linalg.LinAlgError:
        plugin = float("nan")
    Si = np.linalg.inv(Sig)
    Ds = []
    for h in (0, 1):
        m = half == h
        _, Clh = _covs(X[:, m], Y[:, m], mu)
        Ds.append(_sig(C0, Clh)[1])
    cv = float(np.trace(Si @ Ds[0] @ Si @ Ds[1]))
    # held-out DV: fit log-ratio on one half, evaluate on the other, average both directions
    dvs = []
    for h in (0, 1):
        tr, te = half != h, half == h
        C0t, Clt = _covs(X[:, tr], Y[:, tr], mu)
        C0t = C0t + ridge * np.trace(C0t) / k * np.eye(k)
        St, Dt = _sig(C0t, Clt)
        try:
            Q = np.linalg.inv(St - Dt) - np.linalg.inv(St + Dt)    # log pf/pr = 0.5 z'Qz (dets equal)
        except np.linalg.LinAlgError:
            continue
        Z = np.vstack([X[:, te] - mu[:, None], Y[:, te] - mu[:, None]])
        hz = 0.5 * np.einsum("in,ij,jn->n", Z, Q, Z)
        m = (-hz).max()
        dvs.append(float(hz.mean() - (m + math.log(np.mean(np.exp(-hz - m))))))
    return dict(plugin=float(plugin), cv=cv, dv=float(np.mean(dvs)) if dvs else float("nan"),
                n=int(X.shape[1]))


def plugin_irrev_total(segs_total, edges_q):
    """E0 (G5 estimator) pooled over segments: S cut by edges_q, KL of pair joint vs reverse."""
    L = len(edges_q) + 1
    J = np.zeros((L, L))
    for s in segs_total:
        q = np.searchsorted(edges_q, s, side="right")
        if len(q) > 1:
            np.add.at(J, (q[:-1], q[1:]), 1)
    J += 0.5
    J /= J.sum()
    return float((J * np.log(J / J.T)).sum())


def rebin(x, f):
    """sum consecutive groups of f bins (units x bins)."""
    n = (x.shape[1] // f) * f
    return x[:, :n].reshape(x.shape[0], -1, f).sum(2)


def project(segs50, k, tau, W=None):
    """segs50: list of unit x bin count arrays at 50 ms. Rebin to tau, sqrt, project on W (units x k).
    If W is None, PCA on the pooled rebinned data. Returns list of (k x n) and W, mean."""
    f = max(1, int(round(tau / B)))
    R = [np.sqrt(rebin(s, f).astype(float)) for s in segs50 if s.shape[1] >= 2 * f]
    if W is None:
        P = np.concatenate(R, 1)
        mu = P.mean(1)
        U, sv, _ = np.linalg.svd(P - mu[:, None], full_matrices=False)
        W = (U[:, :k], mu)
    Wk, mu = W
    return [Wk.T @ (r - mu[:, None]) for r in R], W


# ----------------------------------------------------------------------------- theory: OU checks
def ou_exact_pair_kl(gam, om, dt):
    """exact KL of (x_t, x_t+dt) vs reverse for 2D OU dx = -(gam I - om J) x dt + sqrt(2) dW."""
    J = np.array([[0, -1.0], [1.0, 0]])
    C0 = np.eye(2) / gam
    R = np.cos(om * dt) * np.eye(2) + np.sin(om * dt) * J
    Cl = C0 @ (math.exp(-gam * dt) * R).T
    Sig, D = _sig(C0, Cl)
    return 0.5 * (np.trace(np.linalg.solve(Sig - D, Sig + D)) - 4)


def ou_sim(gam, om, dt, n, rng, d=2):
    """exact discretisation of the rotating OU in the first two coordinates (+ reversible extra dims)."""
    J = np.array([[0, -1.0], [1.0, 0]])
    a = math.exp(-gam * dt)
    M = a * (math.cos(om * dt) * np.eye(2) + math.sin(om * dt) * J)
    sd = math.sqrt((1 - a * a) / gam)
    x = np.zeros((d, n))
    x[:, 0] = rng.normal(0, 1 / math.sqrt(gam), d)
    noise = rng.normal(0, sd, (d, n))
    for t in range(1, n):
        x[:2, t] = M @ x[:2, t - 1] + noise[:2, t]
        if d > 2:
            x[2:, t] = a * x[2:, t - 1] + noise[2:, t]
    return x


def poisson_pop(x, n_units, rng, r0=5.0, gain=0.6):
    """population of Poisson units driven by the latent x (d x n), 50 ms bins."""
    Wm = rng.normal(0, 1, (n_units, x.shape[0]))
    Wm /= np.linalg.norm(Wm, axis=1, keepdims=True)
    z = gain * (Wm @ x) * math.sqrt(1.0)
    lam = r0 * B * np.exp(z - 0.5 * gain ** 2)
    return rng.poisson(lam).astype(np.int32)


def theory(out, log=print):
    from .sleep_time import decode_mi
    rng = np.random.default_rng(20261210)
    res = {}
    # 1. estimator validation on OU with known EP: exact pair KL vs plug-in / cv / DV
    val = []
    for gam, om in [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 2.0), (0.2, 0.5), (5.0, 3.0)]:
        x = ou_sim(gam, om, 0.05, 200_000, rng)
        segs = [x[:, i:i + 1200] for i in range(0, x.shape[1] - 1199, 1200)]
        for lag in (1, 5, 20):
            e = gauss_irrev(segs, lag)
            val.append(dict(gam=gam, om=om, lag_s=lag * 0.05, exact=ou_exact_pair_kl(gam, om, lag * 0.05),
                            ep_rate=2 * om * om / gam, **{k: e[k] for k in ("plugin", "cv", "dv")}))
    res["estimator_validation"] = val
    log("[TD] estimator validation: " + "; ".join(f"om={v['om']} lag={v['lag_s']}: exact {v['exact']:.4f} "
                                                  f"cv {v['cv']:.4f} dv {v['dv']:.4f}" for v in val[:9]))
    # 2. coarse-graining: same latent, observed through Poisson units -> estimators vs k
    cg = []
    x = ou_sim(1.0, 1.0, 0.05, 72_000, rng, d=6)
    X = poisson_pop(x, 60, rng)
    segs = [X[:, i:i + 1200] for i in range(0, X.shape[1] - 1199, 1200)]
    for k in (1, 2, 5, 10):
        for tau in (0.05, 0.25, 1.0):
            P, _ = project(segs, k, tau)
            e = gauss_irrev(P, 1)
            cg.append(dict(k=k, tau=tau, exact_latent=ou_exact_pair_kl(1.0, 1.0, tau), **e))
    res["coarse_graining"] = cg
    # 3. quenched time count vs EP for the rotating OU (fixed stationary law, varying circulation)
    qt = []
    for tc in (2.0, 10.0, 30.0):
        gam = 1.0 / tc
        for per in (math.inf, 240.0, 60.0, 20.0, 5.0, 1.0):
            om = 0.0 if per == math.inf else 2 * math.pi / per
            vals = []
            for rep in range(6):
                x = ou_sim(gam, om, B, 1200, rng)
                X = poisson_pop(x * math.sqrt(gam), 40, rng, gain=0.8)
                vals.append(decode_mi(X, 12, rng, 10)[0])
            qt.append(dict(tau_c=tc, period=per, ep_rate=2 * om * om / gam, lnNT=float(np.mean(vals)),
                           lnNT_se=float(np.std(vals) / math.sqrt(len(vals)))))
            log(f"[TD] OU tau_c={tc} period={per}: EP {2 * om * om / gam:.3g}/s lnNT {np.mean(vals):.3f}")
    res["quenched_count_vs_ep"] = qt
    # 4. reversal invariance: decode on time-reversed stretches gives the same count
    rv = []
    for rep in range(6):
        x = ou_sim(0.1, 2 * math.pi / 60, B, 1200, rng)
        X = poisson_pop(x * math.sqrt(0.1), 40, rng, gain=0.8)
        r1 = np.random.default_rng(rep)
        r2 = np.random.default_rng(rep)
        rv.append((decode_mi(X, 12, r1, 10)[1], decode_mi(X[:, ::-1].copy(), 12, r2, 10)[1]))
    res["reversal_invariance"] = dict(pairs=rv, max_abs_diff=float(max(abs(a - b) for a, b in rv)))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "theory.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "theory":
        theory(sys.argv[3] if len(sys.argv) > 3 else "td_out")
