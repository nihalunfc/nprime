"""Study C2: the universe as an entropy optimisation.

Question (nihal, 2026-12-08): can t = 0 be read as the maximally structured,
minimum-entropy state, and cosmic history as an optimisation that spreads
energy toward equilibrium? Can data analytics and multi-dimensional models
test it?

What this module computes (every number is labelled in the write-up):

R1  Proven identity. For a flat universe of non-interacting fluids the density
    fractions obey the replicator equation  Omega_i' = Omega_i (f_i - fbar)
    with fitness f_i = -3 w_i and ' = d/dln a. With constant w_i this is the
    Shahshahani (= Fisher-Rao) natural-gradient ascent of fbar = 1 - 2q, so
    Fisher's fundamental theorem gives dq/dln a = -(9/2) Var_Omega(w) <= 0:
    acceleration can only grow. Lyapunov function:
    KL(dark-energy vertex || Omega) = -ln Omega_de = ln(S_dS,inst / S_H).
R2  Price decomposition on real fits: dq/dln a = -(9/2) Var(w) + (3/2) Omega_de w'.
    A rising q today means w changes in time (the "fitness" drifts).
R3  Horizon entropy S_H(t): convex -> concave. In LCDM (no radiation) the
    inflection is exactly where Omega_L = 1/3, the same moment as q = 0.
R4  Greedy versus bounded: at fixed state today, larger w gives more horizon
    entropy at every later time, but only w -> -1 gives a finite maximum.
R5  Fisher-Rao length of cosmic history on the composition simplex.
R6  Multi-dimensional analysis: functional PCA of q(z) over posterior
    samples of six models, diffusion map of the pooled states.
R7  Entropy ledger and gravitational-clumping index (Penrose / Weyl).
R8  Causal-entropic weighting of Lambda (Bousso et al. 2007 style).
R9  The end state: what an entropy maximum demands of w(a).

Data: posterior chains written by ``nprime cosmo`` (study C1). ``--quick``
runs short BAO+CMB chains instead (no download; for CI).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import cosmo as C

HBAR = 1.054571817e-34
G_N = 6.67430e-11
C_SI = 2.99792458e8
MSUN = 1.98847e30
T_P = 5.391247e-44                              # Planck time, s


# ---------------------------------------------------------------- composition
def composition(model, p, lna):
    """Density fractions, equations of state and dw/dlna of dark energy on a ln a grid.

    Returns dict(Or, Om, Ode, wde, dwde, weff, q, E). Radiation (w = 1/3), matter (w = 0, the
    massive neutrino counted as matter) and dark energy (whatever the model says)."""
    lna = np.asarray(lna, float)
    a = np.exp(lna)
    Om0, h = p[0], p[1]
    Or0 = C.OMEGA_R_H2 / h**2
    Ode0 = 1 - Om0 - Or0
    rm, rr = Om0 * a**-3, Or0 * a**-4
    if model in ("lcdm", "wcdm", "w0wa"):
        if model == "lcdm":
            w, dw = -np.ones_like(a), np.zeros_like(a)
            lnde = np.zeros_like(a)
        elif model == "wcdm":
            w, dw = p[3] * np.ones_like(a), np.zeros_like(a)
            lnde = -3 * (1 + p[3]) * lna
        else:
            w0, wa = p[3], p[4]
            w, dw = w0 + wa * (1 - a), -wa * a
            lnde = -3 * (1 + w0 + wa) * lna - 3 * wa * (1 - a)
        rde = Ode0 * np.exp(lnde)
        E2 = rm + rr + rde
    else:
        E = C.hubble_E(model, p, a, lna)
        E2 = E**2
        rde = E2 - rm - rr
        with np.errstate(divide="ignore", invalid="ignore"):
            lnr = np.log(np.abs(rde))
        w = -1 - np.gradient(lnr, lna) / 3
        dw = np.gradient(w, lna)
    Or, Om, Ode = rr / E2, rm / E2, rde / E2
    weff = Or / 3 + Ode * w
    return dict(a=a, lna=lna, Or=Or, Om=Om, Ode=Ode, wde=w, dwde=dw, weff=weff,
                q=0.5 * (1 + 3 * weff), E=np.sqrt(E2))


def price_terms(c):
    """dq/dlna = selection + drift (Price equation for the replicator fitness f = -3w)."""
    W = np.vstack([np.full_like(c["a"], 1 / 3), np.zeros_like(c["a"]), c["wde"]])
    P = np.vstack([c["Or"], c["Om"], c["Ode"]])
    mean = (P * W).sum(0)
    var = (P * (W - mean) ** 2).sum(0)
    return -4.5 * var, 1.5 * c["Ode"] * c["dwde"]


# ---------------------------------------------------------------- R1 identity checks
def r1_identity(p):
    """Integrate the replicator ODE and compare with the closed-form LCDM fractions."""
    from scipy.integrate import solve_ivp
    lna = np.linspace(math.log(1e-6), math.log(50.0), 4000)
    c = composition("lcdm", p, lna)
    f = np.array([-1.0, 0.0, 3.0])               # fitness -3w for r, m, Lambda
    def rhs(_, x):
        return x * (f - x @ f)
    x0 = np.array([c["Or"][0], c["Om"][0], c["Ode"][0]])
    sol = solve_ivp(rhs, (lna[0], lna[-1]), x0, t_eval=lna, rtol=1e-11, atol=1e-14, method="DOP853")
    X = np.vstack([c["Or"], c["Om"], c["Ode"]])
    err_rep = float(np.max(np.abs(sol.y - X)))
    # Fisher's theorem: d fbar / dlna = Var(f)
    fbar = (X * f[:, None]).sum(0)
    var = (X * (f[:, None] - fbar) ** 2).sum(0)
    err_fisher = float(np.max(np.abs(np.gradient(fbar, lna) - var)[5:-5]))
    # q monotone; KL Lyapunov equals the horizon-entropy deficit
    q = c["q"]
    S_H = 1 / c["E"] ** 2                          # S_H / S_H(today) = (H0/H)^2
    S_dS = 1 / (1 - p[0] - C.OMEGA_R_H2 / p[1] ** 2)   # S_dS / S_H(today) = H0^2 / H_L^2 = 1/Omega_L0
    kl = -np.log(c["Ode"])
    deficit = np.log(S_dS / S_H)
    # Shahshahani gradient: the flow equals g^{-1} grad V projected on the simplex, V = f.x
    G = X * (f[:, None] - fbar)                      # x_i (f_i - fbar) is exactly that projection
    err_grad = float(np.max(np.abs(G - np.gradient(X, lna, axis=1))[:, 5:-5]))
    return dict(max_err_replicator=err_rep, max_err_fisher_theorem=err_fisher,
                max_err_shahshahani=err_grad, q_monotone=bool(np.all(np.diff(q) <= 1e-12)),
                max_err_kl_equals_entropy_deficit=float(np.max(np.abs(kl - deficit))),
                kl_monotone=bool(np.all(np.diff(kl) <= 1e-12)))


# ---------------------------------------------------------------- R2/R3 per-sample diagnostics
ZGRID = np.linspace(0.0, 3.0, 301)
LNA_OBS = -np.log1p(ZGRID)


def inflection_and_onset(model, p):
    """z where q = 0 (acceleration onset) and z where d^2 S_H/dt^2 = 0 (entropy inflection)."""
    lna = np.linspace(math.log(1 / 21.0), math.log(3.0), 3000)
    c = composition(model, p, lna)
    # sign of S'' (cosmic time) = sign of d/dlna ln[(1+weff)/E]
    u = np.log(np.clip(1 + c["weff"], 1e-300, None)) - np.log(c["E"])
    du = np.gradient(u, lna)
    def last_cross(y):
        s = np.where(np.diff(np.sign(y)) != 0)[0]
        if not len(s):
            return float("nan")
        i = s[np.argmin(np.abs(lna[s]))]               # the crossing nearest to today
        x = lna[i] - y[i] * (lna[i + 1] - lna[i]) / (y[i + 1] - y[i])
        return float(math.exp(-x) - 1)
    z_q = last_cross(c["q"])
    z_s = last_cross(du)
    od = np.interp(-math.log1p(z_s), lna, c["Ode"]) if math.isfinite(z_s) else float("nan")
    return z_q, z_s, float(od)


def sample_diagnostics(model, p):
    c = composition(model, p, LNA_OBS[::-1])           # ascending ln a: z = 3 -> 0
    sel, drift = price_terms(c)
    dq = np.gradient(c["q"], c["lna"])
    q = c["q"][::-1]                                    # back on ZGRID order (z ascending)
    i_min = int(np.argmin(q))
    z_q, z_s, od_s = inflection_and_onset(model, p)
    return dict(q=q, q0=float(q[0]), dq0=float(dq[-1]), sel0=float(sel[-1]), drift0=float(drift[-1]),
                zqmin=float(ZGRID[i_min]), qmin=float(q[i_min]),
                nonmono=bool(np.any(dq[c["lna"] <= 0] > 1e-6)),
                z_acc=z_q, z_infl=z_s, Ode_infl=od_s,
                wde0=float(c["wde"][-1]), Ode0=float(c["Ode"][-1]))


def posterior_tests(chains, combos, models, nmax=600, seed=3):
    rng = np.random.default_rng(seed)
    out, qbands = {}, {}
    for cname in combos:
        for m in models:
            key = (cname, m)
            if key not in chains:
                continue
            ch = chains[key]
            idx = rng.choice(len(ch), size=min(nmax, len(ch)), replace=False)
            D = [sample_diagnostics(m, ch[i]) for i in idx]
            arr = lambda k: np.array([d[k] for d in D], float)
            pct = lambda x: dict(median=float(np.nanmedian(x)), p16=float(np.nanpercentile(x, 16)),
                                 p84=float(np.nanpercentile(x, 84)))
            dq0 = arr("dq0")
            gap = arr("z_infl") - arr("z_acc")
            e = dict(n=len(D), q0=pct(arr("q0")), dq0=pct(dq0), P_dq0_positive=float(np.mean(dq0 > 0)),
                     P_q_nonmonotone=float(np.mean(arr("nonmono"))), zqmin=pct(arr("zqmin")),
                     selection0=pct(arr("sel0")), drift0=pct(arr("drift0")),
                     z_acc=pct(arr("z_acc")), z_infl=pct(arr("z_infl")), Ode_at_infl=pct(arr("Ode_infl")),
                     infl_minus_acc=pct(gap))
            # Gaussian-equivalent significance of dq0 > 0 (one-sided, from the sample fraction)
            from scipy.stats import norm
            P = min(max(e["P_dq0_positive"], 0.5 / len(D)), 1 - 0.5 / len(D))
            e["sigma_dq0_positive"] = float(norm.ppf(P))
            out.setdefault(cname, {})[m] = e
            Q = np.array([d["q"] for d in D])
            qbands[key] = np.percentile(Q, [2.5, 16, 50, 84, 97.5], axis=0)
    return out, qbands


# ---------------------------------------------------------------- R4 greedy vs bounded
def r4_greedy(p, ws=(-1.0, -0.9, -0.8, -2 / 3, -1 / 3, 0.0)):
    """Same state today (fit's Omega_m, H0), dark energy with constant w from today on."""
    Om, h = p[0], p[1]
    Or = C.OMEGA_R_H2 / h**2
    Ode = 1 - Om - Or
    lna = np.linspace(0, math.log(1e4), 6000)
    a = np.exp(lna)
    tH = 977.792 / (100 * h)
    res, curves = {}, {}
    for w in ws:
        E = np.sqrt(Om * a**-3 + Or * a**-4 + Ode * a ** (-3 * (1 + w)))
        t = np.concatenate([[0], np.cumsum(0.5 * (1 / E[1:] + 1 / E[:-1]) * np.diff(lna))]) * tH
        lnS = -2 * np.log(E)                           # S_H / S_H(today)
        r = {}
        for T in (10.0, 100.0, 1000.0):
            r[f"lnS_at_+{int(T)}Gyr"] = float(np.interp(T, t, lnS)) if t[-1] >= T else None
        r["S_end_finite"] = bool(abs(w + 1) < 1e-12)
        r["S_end_over_today"] = float(1 / Ode) if r["S_end_finite"] else None
        res[f"{w:.3f}"] = r
        sel = t < 120
        curves[f"{w:.3f}"] = dict(t=t[sel][::20].tolist(), lnS=lnS[sel][::20].tolist())
    return res, curves


# ---------------------------------------------------------------- R5 Fisher-Rao length
def fisher_rao(model, p, lna0=math.log(1e-9), lna1=math.log(1e5), n=20000):
    lna = np.linspace(lna0, lna1, n)
    c = composition(model, p, lna)
    X = np.vstack([c["Or"], c["Om"], c["Ode"]])
    Wm = np.vstack([np.full_like(lna, 1 / 3), np.zeros_like(lna), c["wde"]])
    mean = (X * Wm).sum(0)
    speed = 3 * np.sqrt((X * (Wm - mean) ** 2).sum(0))
    L = np.concatenate([[0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(lna))])
    geo = 2 * math.acos(min(1.0, float(np.sum(np.sqrt(X[:, 0] * X[:, -1])))))
    today = float(np.interp(0.0, lna, L))
    # composition state at the moment the Fisher-Rao clock is half way
    half = float(np.interp(L[-1] / 2, L, lna))
    return dict(length_total=float(L[-1]), geodesic=geo, efficiency=geo / float(L[-1]),
                length_until_today=today, fraction_done_today=today / float(L[-1]),
                z_halfway=float(math.exp(-half) - 1), speed_today=float(np.interp(0.0, lna, speed)),
                curve=dict(lna=lna[::100].tolist(), L=L[::100].tolist(), speed=speed[::100].tolist()))


# ---------------------------------------------------------------- R6 multi-dimensional analysis
def r6_multidim(chains, cname, models, per_model=150, seed=5):
    rng = np.random.default_rng(seed)
    Q, lab, Ws = [], [], []
    states, slab = [], []
    lna_states = np.linspace(-math.log(1 + 3000.0), math.log(4.0), 60)
    for m in models:
        ch = chains.get((cname, m))
        if ch is None:
            continue
        idx = rng.choice(len(ch), size=min(per_model, len(ch)), replace=False)
        for i in idx:
            c = composition(m, ch[i], LNA_OBS[::-1])
            Q.append(c["q"][::-1][::5]); lab.append(m)
            Ws.append(c["wde"][::-1][::5])
            if len(states) < 40 * len(models) * 60:
                s = composition(m, ch[i], lna_states)
                kl = -np.log(np.clip(s["Ode"], 1e-300, None))
                for j in range(0, len(lna_states), 2):
                    states.append([s["Or"][j], s["Om"][j], s["Ode"][j], s["weff"][j], s["q"][j]])
                    slab.append((m, lna_states[j], kl[j], -2 * math.log(s["E"][j])))
    Q = np.array(Q)
    # functional PCA of q(z), z in [0, 3]
    Xc = Q - Q.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = s**2 / np.sum(s**2)
    scores = U[:, :3] * s[:3]
    pc = dict(explained=ev[:6].tolist(), components=Vt[:3].tolist(), z=ZGRID[::5].tolist(),
              n=len(Q), mean=Q.mean(0).tolist())
    # how well do PC1/PC2 separate Lambda-like from evolving-w histories?
    lab = np.array(lab)
    pc["score_by_model"] = {m: dict(pc1=float(np.mean(scores[lab == m, 0])), pc1_sd=float(np.std(scores[lab == m, 0])),
                                    pc2=float(np.mean(scores[lab == m, 1])))
                            for m in models if np.any(lab == m)}
    pc["scores"] = scores[:, :2].tolist(); pc["labels"] = lab.tolist()
    # number of components to reach 99 % and 99.9 %
    cum = np.cumsum(ev)
    pc["k99"] = int(np.searchsorted(cum, 0.99) + 1); pc["k999"] = int(np.searchsorted(cum, 0.999) + 1)
    # diffusion map on pooled states
    S = np.array(states)
    if len(S) > 2400:
        pick = rng.choice(len(S), 2400, replace=False)
        S, slab = S[pick], [slab[k] for k in pick]
    Z = (S - S.mean(0)) / S.std(0)
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    eps = np.median(d2)
    K = np.exp(-d2 / eps)
    dsum = K.sum(1)
    Kn = K / np.outer(dsum, dsum)                       # alpha = 1 (Coifman-Lafon), removes density
    d2s = Kn.sum(1)
    A = Kn / np.sqrt(np.outer(d2s, d2s))
    vals, vecs = np.linalg.eigh(A)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    psi = vecs / np.sqrt(d2s)[:, None]
    psi1 = psi[:, 1]
    from scipy.stats import spearmanr
    lna_s = np.array([t[1] for t in slab]); kl_s = np.array([t[2] for t in slab]); lnS_s = np.array([t[3] for t in slab])
    rho = {k: float(abs(spearmanr(psi1, v).statistic)) for k, v in
           dict(ln_a=lna_s, KL_entropy_deficit=kl_s, ln_S_H=lnS_s, Omega_de=S[:, 2], q=S[:, 4],
                Omega_r=S[:, 0]).items()}
    # state-space intrinsic dimension: PCA of standardised states
    _, s2, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    ev2 = s2**2 / np.sum(s2**2)
    dm = dict(n=len(S), eigenvalues=vals[1:6].tolist(), spearman_psi1=rho, state_pca=ev2.tolist(),
              psi=psi[:, 1:3].tolist(), color_kl=kl_s.tolist())
    return pc, dm


# ---------------------------------------------------------------- R7 entropy ledger
def madau_dickinson(z):
    """Cosmic star-formation rate density [Msun / yr / Mpc^3] (Madau & Dickinson 2014, eq. 15)."""
    z = np.asarray(z, float)
    return 0.015 * (1 + z) ** 2.7 / (1 + ((1 + z) / 2.9) ** 5.6)


def growth(model, p, lna):
    """Linear growth factor D(a), normalised to 1 today (sub-horizon, smooth dark energy)."""
    from scipy.integrate import solve_ivp
    x = np.linspace(math.log(1e-3), max(0.0, float(np.max(lna))), 3000)
    c = composition(model, p, x)
    dlnE = np.gradient(np.log(c["E"]), x)
    def rhs(t, y):
        dl = np.interp(t, x, dlnE); om = np.interp(t, x, c["Om"])
        return [y[1], -(2 + dl) * y[1] + 1.5 * om * y[0]]
    sol = solve_ivp(rhs, (x[0], x[-1]), [1e-3, 1e-3], t_eval=x, rtol=1e-8, atol=1e-12)
    D = sol.y[0] / np.interp(0.0, x, sol.y[0])
    return np.interp(lna, x, D)


def r7_ledger(p, model="lcdm", entropy_C1=None):
    h = p[1]
    H0 = 100 * h
    H0_si = H0 / (C.MPC / 1e3)
    z, DC, E = C.background(model, p)
    chi = DC[-1] * C.MPC                                  # comoving radius of the observable universe (to z=1500 ~ particle horizon)
    V = 4 / 3 * math.pi * chi**3
    rho_c = 3 * H0_si**2 / (8 * math.pi * G_N)
    M = p[0] * rho_c * V
    S_bh_all = 4 * math.pi * G_N * M**2 / (HBAR * C_SI)    # all matter in one black hole (Penrose's bound)
    S_H0 = C.horizon_entropy(H0)
    Ode = 1 - p[0] - C.OMEGA_R_H2 / h**2
    S_dS = C.horizon_entropy(H0 * math.sqrt(Ode))
    # Egan & Lineweaver (2010) Table 1: the observable universe (their Table 2, 2.03e88 / 1.93e88 / 3.5e78, is the
    # interior of the cosmic event horizon and must not be mixed with the observable-universe black-hole entries)
    cont = dict(cmb_photons=5.40e89, relic_neutrinos=5.16e89, stars=9.5e80, stellar_bh=5.9e97,
                supermassive_bh=3.1e104)
    # history: stellar mass and black-hole mass track the integrated star formation (Madau & Dickinson 2014)
    zz = np.linspace(0, 20, 4001)
    lna = -np.log1p(zz)
    Ez = np.interp(zz, z, E)
    tH = 977.792 / H0 * 1e9                                 # yr per 1/H0
    dt_dz = tH / ((1 + zz) * Ez)
    sfr = madau_dickinson(zz)
    cum = np.concatenate([[0], np.cumsum(0.5 * (sfr[1:] * dt_dz[1:] + sfr[:-1] * dt_dz[:-1]) * np.diff(zz))])
    formed_after = cum                                     # mass formed between z and 0
    frac = 1 - formed_after / formed_after[-1]             # fraction of today's stars already formed at z
    D = growth(model, p, lna)
    sig8 = 0.81 * D
    hist = []
    for zi in (0, 0.5, 1, 2, 3, 6, 10, 20, 1089.9):
        f = float(np.interp(zi, zz, frac)) if zi <= 20 else 0.0
        S_rad = cont["cmb_photons"] + cont["relic_neutrinos"]
        S = S_rad + cont["stars"] * f + cont["stellar_bh"] * f + cont["supermassive_bh"] * f**2
        Hz = H0 * float(np.interp(zi, z, E))
        s8 = float(np.interp(zi, zz, sig8)) if zi <= 20 else float(0.81 * growth(model, p, np.array([-math.log1p(zi)]))[0])
        hist.append(dict(z=zi, S_total=S, log10_S=math.log10(S), log10_S_over_Smax=math.log10(S / S_bh_all),
                         S_H=C.horizon_entropy(Hz), sigma8=s8, formed_frac=f))
    return dict(M_obs_kg=M, M_obs_Msun=M / MSUN, S_max_matter_BH=S_bh_all, log10_S_max=math.log10(S_bh_all),
                S_H_today=S_H0, S_dS=S_dS, contents=cont, history=hist,
                penrose_log10_log10_odds=math.log10((S_bh_all - sum(cont.values())) / math.log(10)),
                planck_ticks_per_hubble_time_today=math.sqrt(S_H0 / math.pi),
                planck_ticks_per_hubble_time_dS=math.sqrt(S_dS / math.pi),
                check_ticks=(1 / H0_si) / T_P)


# ---------------------------------------------------------------- R8 causal-entropic weighting of Lambda
def r8_cep(p, nL=121, lo=-3.0, hi=3.0, sigma0=1.5):
    """p(log Lambda) proportional to Lambda * (entropy produced by dust-reprocessed starlight in the causal diamond).

    Physical matter, radiation and the star-formation history in cosmic time are held at the observed values;
    Lambda changes (A) only the causal diamond, (B) the diamond and halo formation (Press-Schechter collapsed
    fraction with the growth factor of each universe)."""
    from scipy.integrate import solve_ivp
    from scipy.special import erfc
    Om, h = p[0], p[1]
    Or = C.OMEGA_R_H2 / h**2
    L_obs = 1 - Om - Or
    tH = 977.792 / (100 * h)                               # Gyr per 1/H0
    lna = np.linspace(math.log(1e-7), math.log(1e6), 30000)
    a = np.exp(lna)
    def hist(L):
        E = np.sqrt(Om * a**-3 + Or * a**-4 + L)
        t = np.concatenate([[0], np.cumsum(0.5 * (1 / E[1:] + 1 / E[:-1]) * np.diff(lna))]) * tH + a[0] ** 2 / (2 * math.sqrt(Or)) * tH
        f = 1 / (a * E)
        eta = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(lna))]) + a[0] / math.sqrt(Or)
        eta_inf = eta[-1] + 1 / (a[-1] * math.sqrt(L)) if L > 0 else np.inf   # tail of int da/(a^2 H) with H -> sqrt(L)
        return E, t, eta, eta_inf
    E0, t0, _, _ = hist(L_obs)
    z_of = 1 / a - 1
    t_today = float(np.interp(0.0, lna, t0))
    # SFR(t) of our universe, in cosmic time; after today it follows the same formula in a (z < 0)
    sfr_t = madau_dickinson(np.clip(z_of, -0.999, None))
    sfr_t[a > 1] = madau_dickinson(0.0) * a[a > 1] ** -2.7 / (1 + (1 / (a[a > 1] * 2.9)) ** 5.6) * (1 + 1 / 2.9**5.6)
    def growthD(E):
        dlnE = np.gradient(np.log(E), lna)
        om = Om * a**-3 / E**2
        x = lna[::10]
        def rhs(tt, y):
            return [y[1], -(2 + np.interp(tt, lna, dlnE)) * y[1] + 1.5 * np.interp(tt, lna, om) * y[0]]
        s = solve_ivp(rhs, (math.log(1e-3), x[-1]), [1e-3, 1e-3], t_eval=x[x >= math.log(1e-3)], rtol=1e-7)
        return s.t, s.y[0]
    xg, Dobs = growthD(E0)
    D0 = float(np.interp(0.0, xg, Dobs))
    tg_obs = np.interp(xg, lna, t0)
    Ls = L_obs * 10 ** np.linspace(lo, hi, nL)
    SA, SB = [], []
    for L in Ls:
        E, t, eta, eta_inf = hist(L)
        r = np.minimum(eta, eta_inf - eta)
        V = 4 / 3 * math.pi * np.clip(r, 0, None) ** 3
        sfr = np.interp(t, t0, sfr_t, right=0.0)                 # same SFR at the same cosmic time
        w = V * sfr * np.gradient(t)
        SA.append(float(np.sum(w)))
        xL, DL = growthD(E)
        tL = np.interp(xL, lna, t)
        DL_t = np.interp(t, tL, DL / D0, left=0)
        Dob_t = np.interp(t, tg_obs, Dobs / D0, left=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fL = erfc(1.686 / (math.sqrt(2) * sigma0 * np.clip(DL_t, 1e-9, None)))
            fo = erfc(1.686 / (math.sqrt(2) * sigma0 * np.clip(Dob_t, 1e-9, None)))
            ratio = np.where(fo > 1e-30, fL / fo, 0.0)
        SB.append(float(np.sum(w * np.clip(ratio, 0, 50))))
    out = {}
    lnL = np.log10(Ls / L_obs)
    for name, S in (("A_diamond_only", np.array(SA)), ("B_diamond_and_halos", np.array(SB))):
        pdf = Ls * S                                              # flat prior in Lambda -> per log: Lambda * weight
        pdf = pdf / np.trapezoid(pdf, lnL)
        cdf = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(lnL))])
        out[name] = dict(P_below_obs=float(np.interp(0.0, lnL, cdf)),
                         median_log10_L_over_obs=float(np.interp(0.5, cdf, lnL)),
                         p16=float(np.interp(0.16, cdf, lnL)), p84=float(np.interp(0.84, cdf, lnL)),
                         peak_log10=float(lnL[np.argmax(pdf)]),
                         pdf=pdf.tolist())
    out["log10_L_over_obs"] = lnL.tolist()
    out["t_today_gyr"] = t_today
    return out


# ---------------------------------------------------------------- R9 the end state
def r9_future(chains, cname, nmax=600, seed=11):
    """For posterior samples: does S_H approach a finite maximum? Pavón-Radicella: S'' < 0 at late times."""
    rng = np.random.default_rng(seed)
    out = {}
    lna = np.linspace(0.0, math.log(1e3), 3000)
    for m, kw in (("lcdm", {}), ("wcdm", {}), ("w0wa", {}), ("w0wa", {"frozen": True}), ("thde", {})):
        ch = chains.get((cname, m))
        if ch is None:
            continue
        idx = rng.choice(len(ch), size=min(nmax, len(ch)), replace=False)
        res = []
        for i in idx:
            p = ch[i]
            if kw.get("frozen"):
                c = composition("w0wa", p, lna)
                # w frozen at w0 after today
                Om, h, _, w0, _ = p
                Or = C.OMEGA_R_H2 / h**2
                Ode = 1 - Om - Or
                a = np.exp(lna)
                E = np.sqrt(Om * a**-3 + Or * a**-4 + Ode * a ** (-3 * (1 + w0)))
                weff = (Or * a**-4 / 3 + Ode * a ** (-3 * (1 + w0)) * w0) / E**2
            elif m == "w0wa":
                # CPL continued; densities in log space
                Om, h, _, w0, wa = p
                Or = C.OMEGA_R_H2 / h**2
                Ode = 1 - Om - Or
                a = np.exp(lna)
                lr = [math.log(Om) - 3 * lna, math.log(Or) - 4 * lna,
                      math.log(Ode) - 3 * (1 + w0 + wa) * lna - 3 * wa * (1 - a)]
                l2 = np.logaddexp(np.logaddexp(lr[0], lr[1]), lr[2])
                E = np.exp(0.5 * l2)
                wde = w0 + wa * (1 - a)
                weff = np.exp(lr[1] - l2) / 3 + np.exp(lr[2] - l2) * wde
            else:
                c = composition(m, p, lna)
                E, weff = c["E"], c["weff"]
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                u = np.log(np.clip(1 + weff, 1e-300, None)) - np.log(E)
            du = np.gradient(u, lna)
            late = du[-200:]
            concave_late = bool(np.all(late < 0))
            finite = bool(abs(weff[-1] + 1) < 1e-3)
            gsl = bool(np.all(weff >= -1 - 1e-9))
            res.append((concave_late, finite, gsl))
        r = np.array(res)
        label = m + ("_frozen" if kw.get("frozen") else "")
        out[label] = dict(P_concave_late=float(r[:, 0].mean()), P_finite_max=float(r[:, 1].mean()),
                          P_gsl=float(r[:, 2].mean()), n=len(r))
    return out


# ---------------------------------------------------------------- driver
def load_chains(path):
    z = np.load(path)
    return {tuple(k.split("|")): z[k] for k in z.files}


def quick_chains(nstep=1500):
    d = C.load_desi()
    out = {}
    for m in ("lcdm", "w0wa", "wcdm"):
        L = C.Likelihood(m, ("desi", "cmb"), False, d, None)
        x, _ = C.fit(L, starts=2)
        ch, _, _ = C.mcmc(L, x, nstep=nstep, seed=2)
        out[("BAO+CMB", m)] = ch[::3]
    return out


def run(out="cosmo_opt", chains_path=None, quick=False):
    t0 = time.time()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    chains = quick_chains() if (quick or chains_path is None) else load_chains(chains_path)
    combos = sorted({k[0] for k in chains})
    main = "BAO+CMB+SN" if "BAO+CMB+SN" in combos else combos[0]
    models = [m for m in ("lcdm", "wcdm", "w0wa", "thde", "lscdm", "hde") if (main, m) in chains]
    pbest = {m: np.median(chains[(main, m)], axis=0) for m in models}
    R = dict(meta=dict(study="C2 the universe as an entropy optimisation", quick=quick, main_combo=main,
                       combos=combos))
    R["p_lcdm"] = pbest["lcdm"].tolist()
    if "w0wa" in pbest:
        R["p_w0wa"] = pbest["w0wa"].tolist()
    R["R1_identity"] = r1_identity(pbest["lcdm"])
    tests, qb = posterior_tests(chains, combos, [m for m in ("lcdm", "wcdm", "w0wa", "thde") if m in models],
                                nmax=200 if quick else 600)
    R["R2_R3_posterior"] = tests
    R["R4_greedy"], curves4 = r4_greedy(pbest["lcdm"])
    R["R5_fisher_rao"] = {m: fisher_rao(m, pbest[m]) for m in ("lcdm", "w0wa", "wcdm") if m in pbest}
    pc, dm = r6_multidim(chains, main, models, per_model=60 if quick else 150)
    R["R6_pca"] = {k: v for k, v in pc.items() if k not in ("scores", "labels")}
    R["R6_diffusion"] = {k: v for k, v in dm.items() if k not in ("psi", "color_kl")}
    R["R7_ledger"] = r7_ledger(pbest["lcdm"])
    R["R8_cep"] = r8_cep(pbest["lcdm"], nL=41 if quick else 121)
    R["R9_future"] = r9_future(chains, main, nmax=200 if quick else 600)
    R["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(R, indent=1, default=float))
    np.savez_compressed(out / "figdata.npz",
                        **{f"qband|{c}|{m}": v for (c, m), v in qb.items()},
                        pc_scores=np.array(pc["scores"]), pc_labels=np.array(pc["labels"]),
                        dm_psi=np.array(dm["psi"]), dm_kl=np.array(dm["color_kl"]))
    (out / "curves4.json").write_text(json.dumps(curves4))
    return R


if __name__ == "__main__":
    import sys
    run(sys.argv[1] if len(sys.argv) > 1 else "cosmo_opt", quick=True)
