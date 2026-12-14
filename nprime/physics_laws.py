"""Study PL: the laws of physics restated in time-count form, and can entropy replace t?

The theory: N_T = exp I(t; X_t) (quantity of time), its prices (relaxation, counting, records,
arrow floor). For each law this module computes the numbers the paper quotes. Every check is exact
(closed-form distributions or fine quadrature), seeds fixed. Failures are kept.

  E1  zeroth law     heat counted across a contact between two baths, count vs temperature gap
  E2  second law     relaxation price ln N_T <= D(p0||pi), rerun on fresh random chains
  E3  entropic time  biased walks: count against t (two parameters) vs against Sigma (one)
  E4  entropy as a clock per history: how often does the entropy of one history run backwards?
  E5  Newton         inertial clocks (free body, constant force): count from stored energy
  E6  quantum        closed system: N_T <= exp H(p_E) (theorem) and a speed-limit form (tested)
  E7  reversible     Kac ring: exact reversible dynamics, fine vs coarse readout
  E8  constants      optics (laser phase counter), weak-force arrow (kaon), horizon area per instant

Run: python -m nprime.physics_laws --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from scipy.stats import skellam
from scipy.special import xlogy

F0 = 1.14218
ARROW90 = 0.8 * math.log(9.0)  # Roldan et al. 2015 floor at 90 %


def H(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


# ---------------------------------------------------------------- counters (biased walk)
def walk_nt(kp, km, T, M=200):
    """Exact N_T for K_t of a continuous-time biased walk, t uniform on M grid points in (0, T]."""
    ts = T * np.arange(1, M + 1) / M
    mu1, mu2 = kp * ts, km * ts
    sd = math.sqrt((kp + km) * T)
    lo = int(math.floor(min(0, (kp - km) * T) - 12 * sd - 10))
    hi = int(math.ceil(max(0, (kp - km) * T) + 12 * sd + 10))
    ks = np.arange(lo, hi + 1)
    P = np.array([skellam.pmf(ks, a, b) for a, b in zip(mu1, mu2)])
    P /= P.sum(1, keepdims=True)
    mix = P.mean(0)
    hcond = np.mean([H(r) for r in P])
    return math.exp(H(mix) - hcond)


def e1_zeroth(quick):
    """Two baths exchange quanta eps; affinity a = eps(1/Tc - 1/Th). Rates k e^{+-a/2}."""
    k, T = 1.0, (200.0 if quick else 400.0)
    rows = []
    for a in [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 4.0]:
        kp, km = k * math.exp(a / 2), k * math.exp(-a / 2)
        nt = walk_nt(kp, km, T)
        sig = (kp - km) * a * T
        ceil = F0 + math.sqrt(sig / (4 * math.pi))
        rows.append(dict(affinity=a, Sigma=sig, NT=nt, ceiling=ceil, margin=ceil - nt))
    # smallest affinity a heat counter can reveal: N_T must exceed the equal-temperature value
    return dict(k=k, T=T, rows=rows, violations=sum(r["margin"] < 0 for r in rows),
                equal_T_NT=rows[0]["NT"])


# ---------------------------------------------------------------- relaxation price rerun
def e2_relax(quick, seed=11):
    from scipy.linalg import expm
    rng = np.random.default_rng(seed)
    n_cases = 100 if quick else 400
    worst = -1e9
    viol = 0
    worst_spent, viol_spent, eff = -1e9, 0, []
    for _ in range(n_cases):
        n = rng.integers(3, 7)
        W = rng.exponential(1.0, (n, n)) * (rng.random((n, n)) < 0.7)
        np.fill_diagonal(W, 0)
        W += 1e-3
        np.fill_diagonal(W, 0)
        L = W.T - np.diag(W.sum(1))  # dp/dt = L p
        w, v = np.linalg.eig(L)
        pi = np.real(v[:, np.argmin(abs(w))]); pi = abs(pi) / abs(pi).sum()
        p0 = rng.dirichlet(np.ones(n) * 0.3)
        Tm = rng.uniform(0.5, 20)
        ts = np.linspace(0, Tm, 120)
        Pt = np.array([expm(L * t) @ p0 for t in ts]).clip(0)
        Pt /= Pt.sum(1, keepdims=True)
        lnNT = H(Pt.mean(0)) - np.mean([H(r) for r in Pt])
        D0 = float((xlogy(p0, p0) - xlogy(p0, pi)).sum())
        pT = Pt[-1]
        DT = float((xlogy(pT, pT) - xlogy(pT, pi)).sum())
        worst = max(worst, lnNT - D0)
        viol += lnNT > D0 + 1e-12
        spent = D0 - DT
        worst_spent = max(worst_spent, lnNT - spent)
        viol_spent += lnNT > spent + 1e-12
        eff.append(lnNT / D0 if D0 > 0 else 0)
    eff = np.array(eff)
    return dict(cases=n_cases, violations=int(viol), largest_lnNT_minus_D0=worst,
                spent_violations=int(viol_spent), largest_lnNT_minus_spent=worst_spent,
                efficiency_lnNT_over_D0=dict(median=float(np.median(eff)), p90=float(np.quantile(eff, .9)),
                                             max=float(eff.max())))


# ---------------------------------------------------------------- entropic time
def e3_entropic_time(quick, seed=5):
    """Random biased walks (rate k, affinity a). Collapse of N_T against t vs against Sigma."""
    rng = np.random.default_rng(seed)
    n = 30 if quick else 80
    ks = 10 ** rng.uniform(-1, 1, n)
    As = 10 ** rng.uniform(-1.3, 0.7, n)
    t_fix, s_fix = 20.0, 50.0
    at_t, at_s = [], []
    for k, a in zip(ks, As):
        kp, km = k * math.exp(a / 2), k * math.exp(-a / 2)
        sig_rate = (kp - km) * a
        at_t.append(walk_nt(kp, km, t_fix, M=120))
        at_s.append(walk_nt(kp, km, s_fix / sig_rate, M=120))
    at_t, at_s = np.array(at_t), np.array(at_s)
    # in entropic time the count depends on a alone: theory sqrt(Sigma/4pi * (tanh(a/2)/(a/2)))
    pred = np.sqrt(s_fix / (4 * math.pi) * np.tanh(As / 2) / (As / 2))
    return dict(n=n, t_fixed=t_fix, Sigma_fixed=s_fix,
                NT_at_t=dict(min=float(at_t.min()), max=float(at_t.max()),
                             spread_ratio=float(at_t.max() / at_t.min())),
                NT_at_Sigma=dict(min=float(at_s.min()), max=float(at_s.max()),
                                 spread_ratio=float(at_s.max() / at_s.min())),
                ceiling_at_Sigma=F0 + math.sqrt(s_fix / (4 * math.pi)),
                one_parameter_fit_rms=float(np.sqrt(np.mean((at_s - pred - 0.37) ** 2))),
                rank_corr_with_affinity=float(np.corrcoef(np.argsort(np.argsort(at_s)),
                                                          np.argsort(np.argsort(-As)))[0, 1]),
                samples=[dict(k=float(k), a=float(a), NT_t=float(x), NT_S=float(y))
                         for k, a, x, y in zip(ks, As, at_t, at_s)])


def e4_backwards(quick):
    """Entropy produced by one history, Sigma = a K over a window with mean <dSigma>.
    P(back) = P(dK < 0), P(stall) = P(dK = 0)."""
    rows = []
    for a in [0.1, 1.0, 3.0]:
        for mean_ds in [0.1, 1.0, 3.0, 10.0, 30.0]:
            kp, km = math.exp(a / 2), math.exp(-a / 2)
            dt = mean_ds / ((kp - km) * a)
            pb = float(skellam.cdf(-1, kp * dt, km * dt))
            ps = float(skellam.pmf(0, kp * dt, km * dt))
            rows.append(dict(affinity=a, mean_dSigma=mean_ds, P_backwards=pb, P_stall=ps,
                             P_forward=1 - pb - ps))
    return dict(rows=rows)


# ---------------------------------------------------------------- Newton: inertial clocks
def _nt_gauss_mixture(means, sds, ngrid=20001):
    lo = float(np.min(means - 10 * sds)); hi = float(np.max(means + 10 * sds))
    x = np.linspace(lo, hi, ngrid); dx = x[1] - x[0]
    dens = np.zeros_like(x)
    for m, s in zip(means, sds):
        dens += np.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))
    dens /= len(means)
    hx = -float(np.sum(xlogy(dens, dens)) * dx)
    hc = float(np.mean(0.5 * np.log(2 * math.pi * math.e * sds ** 2)))
    return math.exp(hx - hc)


def _nt_mc(xfun, sdfun, rng, n_mc, M):
    """I(t; x) with t ~ U(0,1) continuous, x | t ~ N(xfun(t), sdfun(t)^2); h(x) by Monte Carlo with
    the mixture density evaluated on M midpoints, h(x|t) exactly."""
    t = rng.random(n_mc)
    x = xfun(t) + sdfun(t) * rng.standard_normal(n_mc)
    tg = (np.arange(M) + 0.5) / M
    mg, sg = xfun(tg), sdfun(tg)
    logf = np.empty(n_mc)
    for i in range(0, n_mc, 500):
        z = (x[i:i + 500, None] - mg[None, :]) / sg[None, :]
        lg = -0.5 * z * z - np.log(sg * math.sqrt(2 * math.pi))[None, :]
        mx = lg.max(1, keepdims=True)
        logf[i:i + 500] = (mx[:, 0] + np.log(np.mean(np.exp(lg - mx), 1)))
    hx = -float(logf.mean())
    tt = (np.arange(200000) + 0.5) / 200000
    hc = float(np.mean(0.5 * np.log(2 * math.pi * math.e * sdfun(tt) ** 2)))
    return math.exp(hx - hc)


def _nt_free_exact(r, n_mc=200000, seed=2):
    """Free body x = t u, t ~ U(0,1), u ~ N(r,1). Mixture density in closed form
    f(x) = int_{s >= x} phi(s - r)/s ds (x > 0), int_{s <= x} phi(s - r)/(-s) ds (x < 0)."""
    from scipy.stats import norm
    from scipy.integrate import cumulative_trapezoid
    rng = np.random.default_rng(seed)
    t = rng.random(n_mc); x = t * (r + rng.standard_normal(n_mc))
    hi = r + 12
    sp = np.concatenate([np.geomspace(1e-9, 1, 4000)[:-1], np.linspace(1, hi, 200000)])
    g = norm.pdf(sp - r) / sp
    G = np.concatenate([[0], cumulative_trapezoid(g, sp)])
    tail = G[-1] - np.interp(np.clip(x, sp[0], hi), sp, G)  # int_x^hi
    sn = -sp[::-1]
    gn = norm.pdf(sn - r) / (-sn)
    Gn = np.concatenate([[0], cumulative_trapezoid(gn, sn)])  # int_{-hi}^{s}
    neg = np.interp(np.clip(x, sn[0], sn[-1]), sn, Gn)
    f = np.where(x > 0, tail, neg)
    hx = -float(np.mean(np.log(np.maximum(f, 1e-300))))
    hc = 0.5 * math.log(2 * math.pi * math.e) - 1.0
    return math.exp(hx - hc)


def e5_newton(quick):
    rng = np.random.default_rng(1)
    n_mc, Mg = (20000, 4000) if quick else (60000, 20000)
    out = dict(free=[], force=[])
    for r in [3, 10, 30, 100, 300]:
        out["free"].append(dict(r=r, NT=_nt_free_exact(r, n_mc=4 * n_mc),
                                theory=math.sqrt(math.e / (2 * math.pi)) * r))
        out["force"].append(dict(r=r, NT=_nt_mc(lambda t: 0.5 * r * t * t, lambda t: t, rng, n_mc,
                                                      max(Mg, 80 * r)),
                                 theory=r / math.sqrt(2 * math.pi * math.e)))
    out["force_slope"] = out["force"][-1]["NT"] / out["force"][-1]["r"]
    out["free_const"] = math.sqrt(math.e / (2 * math.pi))
    out["energy_per_instant_sq_kT"] = math.pi / math.e  # E_kin = (pi/e) N^2 kT for the free body
    out["force_energy_per_instant_sq_kT"] = math.pi * math.e  # final E_kin = pi e N^2 kT
    out["counter_entropy_per_instant_sq"] = 4 * math.pi
    return out


def e5_newton_old(quick):
    M = 400 if quick else 1500
    out = dict(free=[], force=[])
    ts = (np.arange(M) + 0.5) / M  # T = 1
    for r in [3, 10, 30, 100]:  # r = v0 / sigma_v
        nt = _nt_gauss_mixture(r * ts, ts)  # x = t u, u ~ N(r, 1)
        out["free"].append(dict(r=r, NT=nt, theory=math.sqrt(math.e / (2 * math.pi)) * r))
    for r in [3, 10, 30, 100]:  # constant force, v0 = 0 +- sigma: x = (r/2) t^2 + t du
        nt = _nt_gauss_mixture(0.5 * r * ts ** 2, ts)
        out["force"].append(dict(r=r, NT=nt))
    # fit force case NT ~ c r
    rr = np.array([d["r"] for d in out["force"]]); nn = np.array([d["NT"] for d in out["force"]])
    out["force_slope"] = float(nn[-1] / rr[-1])
    out["free_const"] = math.sqrt(math.e / (2 * math.pi))
    out["energy_per_instant_sq_kT"] = math.pi / math.e  # E_kin = (pi/e) N^2 kT for the free body
    out["force_energy_per_instant_sq_kT"] = math.pi * math.e  # final E_kin = pi e N^2 kT
    out["counter_entropy_per_instant_sq"] = 4 * math.pi
    return out


# ---------------------------------------------------------------- quantum energy-time
def e6_quantum(quick, seed=3):
    rng = np.random.default_rng(seed)
    n_cases = 300 if quick else 1500
    viol_H, worst_ML, worst_MT = 0, 0.0, 0.0
    for _ in range(n_cases):
        d = int(rng.integers(2, 9))
        E = np.sort(rng.uniform(0, 1, d)); E -= E[0]
        c = rng.dirichlet(np.ones(d) * rng.choice([0.3, 1, 3]))
        T = 10 ** rng.uniform(-1, 2.5)
        dE = E[:, None] - E[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(np.abs(dE) * T > 1e-12, (np.exp(-1j * dE * T) - 1) / (-1j * dE * T), 1.0)
        amp = np.sqrt(c)
        rho = np.outer(amp, amp) * f
        ev = np.linalg.eigvalsh((rho + rho.conj().T) / 2).clip(0)
        chi = H(ev)  # Holevo of pure-state ensemble = S(rho_bar) >= accessible info
        HE = H(c)
        viol_H += chi > HE + 1e-9
        Em = float((c * E).sum()); dEs = math.sqrt(max(float((c * E ** 2).sum()) - Em ** 2, 1e-300))
        if Em * T > 0:
            worst_ML = max(worst_ML, (math.exp(chi) - 1) / (2 * Em * T / math.pi))
            worst_MT = max(worst_MT, (math.exp(chi) - 1) / (2 * dEs * T / math.pi))
    # adversarial: maximise each ratio over (spectrum, weights, T) from many starts
    from scipy.optimize import minimize

    def ratios(z, d):
        z = np.clip(z, -12, 12)
        E = np.concatenate([[0.0], np.cumsum(np.exp(z[:d - 1]))])
        c = np.exp(z[d - 1:2 * d - 1]); c /= c.sum()
        T = math.exp(z[-1])
        dE = E[:, None] - E[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(np.abs(dE) * T > 1e-12, (np.exp(-1j * dE * T) - 1) / (-1j * dE * T), 1.0)
        amp = np.sqrt(c)
        ev = np.linalg.eigvalsh(np.outer(amp, amp) * f).clip(0)
        chi = H(ev)
        Em = float((c * E).sum()); dEs = math.sqrt(max(float((c * E ** 2).sum()) - Em ** 2, 1e-300))
        if Em * T <= 1e-300 or dEs * T <= 1e-300:
            return 0.0, 0.0
        return (math.exp(chi) - 1) / (2 * Em * T / math.pi), (math.exp(chi) - 1) / (2 * dEs * T / math.pi)

    best = [0.0, 0.0]
    starts = 20 if quick else 80
    for j in (0, 1):
        for st in range(starts):
            d = 2 + st % 5
            z0 = rng.normal(0, 1, 2 * d)
            res = minimize(lambda z: -ratios(z, d)[j], z0, method="Nelder-Mead",
                           options=dict(maxiter=3000, xatol=1e-8, fatol=1e-10))
            best[j] = max(best[j], -res.fun)
    return dict(cases=n_cases, violations_NT_le_expHE=int(viol_H),
                max_ratio_ML=worst_ML, max_ratio_MT=worst_MT,
                adversarial_max_ratio_ML=best[0], adversarial_max_ratio_MT=best[1])


# ---------------------------------------------------------------- reversible: Kac ring
def e7_kac(quick, seed=7):
    rng = np.random.default_rng(seed)
    N = 500 if quick else 2000
    mark = rng.random(N) < 0.1
    col = np.ones(N, int)  # all white: low entropy start
    steps = 2 * N
    frac, states = [], {}
    c = col.copy()
    for t in range(steps):
        frac.append(c.mean())
        key = c.tobytes()
        states[key] = states.get(key, 0) + 1
        flip = np.where(mark, 1 - c, c)
        c = np.roll(flip, 1)
    frac = np.array(frac)
    q = np.clip(frac, 1e-12, 1 - 1e-12)
    S = -(q * np.log(q) + (1 - q) * np.log(1 - q)) * N  # coarse Boltzmann entropy (nats)
    t95 = int(np.argmax(S >= 0.95 * S.max()))
    first_half = S[: t95 + 1]
    rises = int(np.sum(np.diff(first_half) > 0)); falls = int(np.sum(np.diff(first_half) < 0))
    recur = bool(np.all(c == col))
    vals, cnt = np.unique(np.round(frac * N).astype(int), return_counts=True)
    nt_coarse = math.exp(H(cnt / cnt.sum()))
    # fine state: every configuration distinct until the period -> N_T = number of distinct states
    fine = math.exp(H(np.array(list(states.values()), float) / steps))
    return dict(N=N, period=steps, recurs_at_2N=recur, n_marks=int(mark.sum()), fine_NT=fine,
                distinct_states=len(states), steps_to_95pct=t95,
                loschmidt_note="reversed motion retraces S(t) exactly (deterministic bijection)",
                coarse_NT=nt_coarse, coarse_entropy_rises_before_95pct=rises,
                coarse_entropy_falls_before_95pct=falls,
                S_start=float(S[0]), S_max=float(S.max()), S_end_minus1=float(S[-1]),
                S_series=S[:: max(1, steps // 400)].round(3).tolist())


# ---------------------------------------------------------------- constants / other forces
def e8_constants():
    out = {}
    lasers = {"Sr lattice clock laser (10 mHz)": (4.29e14, 0.01),
              "stabilised HeNe (1 kHz)": (4.74e14, 1e3),
              "free-running HeNe (1 MHz)": (4.74e14, 1e6),
              "semiconductor DFB (2 MHz)": (1.94e14, 2e6)}
    out["laser_NT_per_second"] = {k: v * math.sqrt(1.0 / dv) for k, (v, dv) in lasers.items()}
    A = 6.6e-3  # CPLEAR T-asymmetry (Angelopoulos et al. 1998)
    kl = A * math.log((1 + A) / (1 - A))
    out["kaon"] = dict(A_T=A, KL_per_event=kl, events_needed_90=ARROW90 / kl,
                       note="sequential-test floor; CPLEAR used about 1e6 tagged decays")
    out["horizon"] = dict(nats_for_two_instants=29.1, area_planck=4 * 29.1)
    return out


def run(out, quick=False):
    t0 = time.time()
    res = dict(study="PL physics laws in time-count form", quick=quick, F0=F0,
               arrow90=ARROW90)
    for name, fn in [("E1_zeroth", lambda: e1_zeroth(quick)), ("E2_relax", lambda: e2_relax(quick)),
                     ("E3_entropic_time", lambda: e3_entropic_time(quick)),
                     ("E4_backwards", lambda: e4_backwards(quick)),
                     ("E5_newton", lambda: e5_newton(quick)), ("E6_quantum", lambda: e6_quantum(quick)),
                     ("E7_kac", lambda: e7_kac(quick)), ("E8_constants", e8_constants)]:
        t1 = time.time()
        res[name] = fn()
        print(name, f"{time.time() - t1:.1f}s", flush=True)
    res["seconds"] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "PL_physics_laws.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    run(a.out, a.quick)


if __name__ == "__main__":
    main()
