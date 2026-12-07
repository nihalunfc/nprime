"""Study T1b, part 3: analytic results, an interacting gas and a quantum many-body clock.

Continues the entropy-based time model (Nihal Vellaramkallingal Sulaiman; see entropic_time.py):

* A1 closed form for the spread of entropic time read from a single history (D1).
     For a walk on a graph with uniform moves, -ln P(history) = sum_k ln deg(s_k), an additive
     functional of a Markov chain. Its asymptotic variance per event is
     sigma^2 = <g, (2Z - I) g>_pi with g = f - <f>_pi, f = ln deg and Z = (I - P + 1 pi^T)^-1,
     so the relative spread of entropic time after n events is sigma / (h sqrt n).
* A2 the quantum (Page-Wootters) results for any number of places x + 1:
     (i)  perfect records: clock-universe entanglement = ln(N + 1) exactly, for any unitary;
     (ii) record entropy = sum over ticks of the row entropy of |U_ij|^2; for a coin-and-shift
          universe (any x) this is n ln x exactly;
     (iii) no records: entanglement <= ln min(N + 1, x + 1, q), q the period of U up to phase.
* G1 an interacting, deterministic, time-reversible gas (WCA disks in a periodic box):
     full Lyapunov spectrum (Benettin QR on the tangent map of velocity Verlet); the spectrum
     pairs (lambda_i + lambda_{-i} = 0, symplectic) and h_KS = sum of positive exponents (Pesin)
     is extensive in the number of particles.
* Q1 a quantum many-body clock with partial records of strength eps: M particles on 4-place
     cavities with a contact interaction; the clock-universe entanglement rises from the
     coherent bound to ln(N + 1) as records sharpen.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from .explained import _plt, _finish, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from .arrow import _tag
from .entropic_time import cavity, _rate, complete_graph


def _vn(G):
    """von Neumann entropy (nats) of a positive matrix normalised to unit trace."""
    G = (G + G.conj().T) / 2
    ev = np.linalg.eigvalsh(G / np.trace(G).real)
    ev = ev[ev > 1e-13]
    return float(-(ev * np.log(ev)).sum())


# ------------------------------------------------------------------ A1
def asymptotic_variance(P, f):
    """Asymptotic variance per step of sum_k f(X_k) for a stationary ergodic chain P."""
    from .entropic_time import _stationary
    pi = _stationary(P)
    g = f - pi @ f
    n = len(pi)
    Z = np.linalg.inv(np.eye(n) - P + np.outer(np.ones(n), pi))
    return float(pi @ (g * ((2 * Z - np.eye(n)) @ g))), pi


def a1_closed_form(Ls=(2, 3, 4, 5, 6, 8, 10, 12), sim_L=6, sim_var=0.16465):
    rows = []
    for L in Ls:
        P = cavity(L)
        f = np.log(np.count_nonzero(P, 1).astype(float))
        var, pi = asymptotic_variance(P, f)
        h = float(pi @ f)
        rows.append(dict(L=L, sites=L ** 3, entropy_rate=round(h, 6), variance_per_event=round(var, 6),
                         spread_ratio=round(math.sqrt(max(var, 0)) / h, 5)))
    exact6 = next(r for r in rows if r["L"] == sim_L)["variance_per_event"]
    # the cavity model itself (complete graph): every place has x neighbours, so the variance is 0
    Pc = complete_graph(26)
    vc, _ = asymptotic_variance(Pc, np.log(np.count_nonzero(Pc, 1).astype(float)))
    return dict(rows=rows, check=dict(L=sim_L, exact=exact6, simulated_D1=sim_var,
                                      rel_diff=round(abs(exact6 - sim_var) / exact6, 4)),
                complete_graph_variance=round(abs(vc), 12),
                formula="sigma^2 = <g,(2Z-I)g>_pi, g = ln deg - h, Z = (I - P + 1 pi^T)^-1; spread = sigma/(h sqrt n)")


# ------------------------------------------------------------------ A2
def _history_gram(U, N, records, start=0, return_records=False):
    """Gram matrix <psi_k|psi_l>/(N+1) of a Page-Wootters history state.
    With records, tick j writes the particle's place into register j (blank = extra level)."""
    d = U.shape[0]
    if not records:
        psi = [np.eye(d)[start].astype(complex)]
        for _ in range(N):
            psi.append(U @ psi[-1])
        A = np.array(psi)
        return A.conj() @ A.T / (N + 1)
    states = []
    shape = [d] + [d + 1] * N
    st = np.zeros(shape, complex)
    st[(start,) + (d,) * N] = 1
    states.append(st.ravel().copy())
    for k in range(N):
        st = np.tensordot(U, st, axes=([1], [0]))
        new = np.zeros_like(st)
        for pos in range(d):
            src = [pos] + [slice(None)] * N; src[k + 1] = d
            dst = [pos] + [slice(None)] * N; dst[k + 1] = pos
            new[tuple(dst)] += st[tuple(src)]
        st = new
        states.append(st.ravel().copy())
    A = np.array(states)
    G = A.conj() @ A.T / (N + 1)
    if return_records:
        prob = (np.abs(st) ** 2).sum(0).ravel()
        prob = prob[prob > 1e-15]
        return G, float(-(prob * np.log(prob)).sum())
    return G


def record_entropy_theory(U, N, start=0):
    """Entropy of the records = path entropy of the classical chain T = |U_ij|^2 (records decohere the paths)."""
    T = np.abs(U.T) ** 2                                  # T[i, j] = P(i -> j) = |U_ji|^2
    lnT = np.where(T > 0, np.log(np.where(T > 0, T, 1)), 0.0)
    rowH = -(T * lnT).sum(1)
    p = np.eye(len(T))[start]
    H = 0.0
    for _ in range(N):
        H += float(p @ rowH)
        p = p @ T
    return H


def a2_quantum_any_x(xs=(2, 3, 4, 5, 6, 7, 8), N_rec=4, N_coh=40, seed=11):
    """(i) perfect records give ln(N+1) for random unitaries of every size;
    (ii) coin-and-shift universe: record entropy n ln x for every x (exact, by construction);
    (iii) without records the entanglement stays below ln(x+1)."""
    rng = np.random.default_rng(seed)
    rows = []
    for x in xs:
        d = x + 1
        Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        Q, R = np.linalg.qr(Z)
        U = Q * (np.diag(R) / np.abs(np.diag(R)))          # Haar-random unitary
        Nr = N_rec if d <= 5 else 3
        S_rec = [_vn(_history_gram(U, n, True)) for n in range(1, Nr)]
        G_last, Hrec = _history_gram(U, Nr, True, return_records=True)
        S_rec.append(_vn(G_last))
        S_coh = [_vn(_history_gram(U, n, False)) for n in range(1, N_coh + 1)]
        rows.append(dict(x=x, recorded=[round(s, 6) for s in S_rec],
                         ln_N_plus_1=[round(math.log(n + 1), 6) for n in range(1, Nr + 1)],
                         coherent_max=round(max(S_coh), 5), ln_x_plus_1=round(math.log(d), 5),
                         coherent_curve=[round(s, 5) for s in S_coh],
                         record_entropy_computed=round(Hrec, 6), record_entropy_theory=round(record_entropy_theory(U, Nr), 6),
                record_ticks=Nr, coin_shift_record_entropy_per_tick=round(math.log(x), 6)))
    # the D5 universe: conference matrix of order 4, U^2 = -I, period 2 -> bound ln 2
    C = np.array([[0, 1, 1, 1], [-1, 0, 1, -1], [-1, -1, 0, 1], [-1, 1, -1, 0]], float)
    U4 = C / math.sqrt(3)
    S4 = [_vn(_history_gram(U4, n, False)) for n in range(1, 41)]
    return dict(rows=rows, conference4_max=round(max(S4), 6), ln2=round(math.log(2), 6),
                theorems=["records: S = ln(N+1) for every unitary (states with different numbers of written registers are orthogonal)",
                          "record entropy = sum_k H(row of |U|^2 at the place occupied); coin-and-shift: n ln x",
                          "no records: S <= ln min(N+1, x+1, period of U up to phase)"])


def fig_a(path, A1, A2):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    ax = axs[0]
    L = [r["sites"] for r in A1["rows"]]
    ax.plot(L, [r["spread_ratio"] for r in A1["rows"]], "o-", color=ORANGE, lw=2, ms=8, label="entropic time: σ/h (exact formula)")
    ax.axhline(1, color=BLUE, lw=1.6, ls="--", label="outside random clock: 1")
    c = A1["check"]
    ax.plot([c["L"] ** 3], [math.sqrt(c["simulated_D1"]) / next(r["entropy_rate"] for r in A1["rows"] if r["L"] == c["L"])],
            "*", color=INK, ms=16, label=f"D1 simulation (6³ cavity), within {c['rel_diff']:.1%}")
    ax.set_xscale("log")
    ax.set_xlabel("number of places in the cavity"); ax.set_ylabel("spread × √n  (smaller = sharper clock)")
    ax.set_ylim(0, 1.15)
    ax.set_title("Closed form for how sharp entropic time is", fontsize=14.5)
    ax.legend(fontsize=10.5, loc="center right")
    _tag(ax, "Proven")
    ax = axs[1]
    cols = [BLUE, ORANGE, AQUA, RED, INK, MUTED, "#b48ead"]
    for r, col in zip(A2["rows"], cols):
        n = np.arange(1, len(r["coherent_curve"]) + 1)
        ax.plot(n, r["coherent_curve"], color=col, lw=1.6, label=f"no records, {r['x'] + 1} places")
        ax.axhline(r["ln_x_plus_1"], color=col, lw=0.8, ls=":")
    n = np.arange(1, 41)
    ax.plot(n, np.log(n + 1), color=INK, lw=2.4, ls="--", label="with records: ln(N + 1), every size")
    ax.set_xlabel("clock ticks N"); ax.set_ylabel("clock–universe entanglement (units of k)")
    ax.set_title("Records: ln(N+1) for any x.  No records: capped at ln(x+1)", fontsize=14)
    ax.legend(fontsize=9.3, loc="lower right", ncol=2)
    _tag(ax, "Proven")
    fig.suptitle("A1–A2 · Analytic results: the single-history clock and the quantum clock for any cavity",
                 x=0.02, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


# ------------------------------------------------------------------ G1
def _wca_kernels():
    import numba as nb

    @nb.njit(cache=True)
    def forces_hessian(q, Lbox, n):
        F = np.zeros(2 * n)
        H = np.zeros((2 * n, 2 * n))
        rc2 = 2.0 ** (1.0 / 3.0)
        V = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                dx = q[2 * i] - q[2 * j]; dy = q[2 * i + 1] - q[2 * j + 1]
                dx -= Lbox * np.round(dx / Lbox); dy -= Lbox * np.round(dy / Lbox)
                r2 = dx * dx + dy * dy
                if r2 < rc2:
                    ir2 = 1.0 / r2; ir6 = ir2 * ir2 * ir2
                    V += 4.0 * ir6 * (ir6 - 1.0) + 1.0
                    # u'(r)/r and u''(r)
                    du_r = -24.0 * ir6 * (2.0 * ir6 - 1.0) * ir2
                    d2u = 24.0 * ir6 * (26.0 * ir6 - 7.0) * ir2
                    F[2 * i] -= du_r * dx; F[2 * i + 1] -= du_r * dy
                    F[2 * j] += du_r * dx; F[2 * j + 1] += du_r * dy
                    rx = dx * dx * ir2; ry = dy * dy * ir2; rxy = dx * dy * ir2
                    hxx = d2u * rx + du_r * (1.0 - rx)
                    hyy = d2u * ry + du_r * (1.0 - ry)
                    hxy = (d2u - du_r) * rxy
                    for a, b, v in ((0, 0, hxx), (1, 1, hyy), (0, 1, hxy), (1, 0, hxy)):
                        H[2 * i + a, 2 * i + b] += v; H[2 * j + a, 2 * j + b] += v
                        H[2 * i + a, 2 * j + b] -= v; H[2 * j + a, 2 * i + b] -= v
        return F, H, V

    return forces_hessian


def _lattice_start(n, Lbox, T, rng):
    m = int(math.ceil(math.sqrt(n)))
    a = Lbox / m
    q = np.array([[(i % m + 0.5) * a, (i // m + 0.5) * a] for i in range(n)]).ravel()
    q += rng.normal(scale=0.05 * a, size=q.size)
    p = rng.normal(scale=math.sqrt(T), size=2 * n)
    p = p.reshape(n, 2); p -= p.mean(0); p = p.ravel()
    return q, p


def lyapunov_gas(n=16, density=0.4, T=1.0, dt=0.004, t_eq=20.0, t_run=300.0, qr_every=10, seed=7):
    """Full Lyapunov spectrum of a 2D WCA gas in a periodic box (Benettin, tangent Verlet)."""
    fh = _wca_kernels()
    rng = np.random.default_rng(seed)
    Lbox = math.sqrt(n / density)
    q, p = _lattice_start(n, Lbox, T, rng)
    D = 2 * n
    F, H, V = fh(q, Lbox, n)
    for _ in range(int(t_eq / dt)):
        p += 0.5 * dt * F; q += dt * p; F, H, V = fh(q, Lbox, n); p += 0.5 * dt * F
    # tangent vectors: columns of a 2D x 2D matrix [dq; dp]
    W = np.linalg.qr(rng.normal(size=(2 * D, 2 * D)))[0]
    acc = np.zeros(2 * D)
    steps = int(t_run / dt)
    E0 = 0.5 * p @ p + V
    for s in range(1, steps + 1):
        dq, dp = W[:D], W[D:]
        dp = dp - 0.5 * dt * (H @ dq)
        p += 0.5 * dt * F
        q += dt * p
        dq = dq + dt * dp
        F, H, V = fh(q, Lbox, n)
        p += 0.5 * dt * F
        dp = dp - 0.5 * dt * (H @ dq)
        W = np.vstack([dq, dp])
        if s % qr_every == 0:
            Qm, R = np.linalg.qr(W)
            acc += np.log(np.abs(np.diag(R)))
            W = Qm
    lam = np.sort(acc / t_run)[::-1]
    E1 = 0.5 * p @ p + V
    # 6 exponents vanish (total momentum 2, translation 2, energy and time shift 2): 2n - 3 are positive
    pos = lam[: 2 * n - 3]
    return dict(n=n, density=density, T=T, spectrum=[round(float(v), 5) for v in lam],
                h_ks=round(float(pos.sum()), 5), lambda_max=round(float(lam[0]), 5),
                zero_exponents=[round(float(v), 4) for v in lam[2 * n - 3: 2 * n + 3]],
                pairing_error=round(float(np.max(np.abs(lam + lam[::-1]))), 5),
                energy_drift=round(float(abs(E1 - E0) / abs(E0)), 7))


def g1_gas(ns=(4, 8, 12, 16, 24), density=0.4, densities=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6), n_dens=12, log=print):
    rows = []
    for n in ns:
        r = lyapunov_gas(n=n, density=density)
        rows.append(r); log(f"  gas n={n}: h_KS={r['h_ks']}, pairing {r['pairing_error']}")
    drows = []
    for rho in densities:
        r = lyapunov_gas(n=n_dens, density=rho, t_run=200.0)
        drows.append(dict(density=rho, h_ks=r["h_ks"], h_per_particle=round(r["h_ks"] / n_dens, 5),
                          lambda_max=r["lambda_max"]))
    big = max(rows, key=lambda r: r["n"])
    fit = np.polyfit([r["n"] for r in rows], [r["h_ks"] for r in rows], 1)
    return dict(rows=rows, density_rows=drows, extensive_fit_slope=round(float(fit[0]), 5),
                extensive_fit_intercept=round(float(fit[1]), 5), largest=dict(n=big["n"], spectrum=big["spectrum"]))


def fig_g(path, G):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.8), dpi=100)
    ax = axs[0]
    sp = np.array(G["largest"]["spectrum"])
    i = np.arange(1, len(sp) + 1)
    ax.plot(i, sp, "o", color=ORANGE, ms=5, label="λᵢ (largest first)")
    ax.plot(i, -sp[::-1], "x", color=BLUE, ms=5, label="−λ from the other end")
    ax.axhline(0, color=FAINT, lw=1)
    ax.set_xlabel("exponent index"); ax.set_ylabel("Lyapunov exponent (per unit time)")
    ax.set_title(f"{G['largest']['n']} disks: exponents in ± pairs", fontsize=13.5)
    ax.legend(fontsize=10.5)
    _tag(ax, "Established physics")
    ax = axs[1]
    n = np.array([r["n"] for r in G["rows"]]); h = np.array([r["h_ks"] for r in G["rows"]])
    ax.plot(n, h, "o", color=AQUA, ms=9, label="h_KS = sum of positive exponents")
    xx = np.linspace(0, n.max() * 1.05, 10)
    ax.plot(xx, G["extensive_fit_slope"] * xx + G["extensive_fit_intercept"], color=INK, lw=1.2, ls="--",
            label=f"straight line: {G['extensive_fit_slope']:.3f} per particle")
    ax.set_xlabel("number of particles"); ax.set_ylabel("entropy production of histories, h_KS")
    ax.set_title("h_KS grows with particle number", fontsize=13.5)
    ax.legend(fontsize=10.5, loc="upper left")
    _tag(ax, "Model")
    ax = axs[2]
    d = [r["density"] for r in G["density_rows"]]
    ax.plot(d, [r["h_per_particle"] for r in G["density_rows"]], "o-", color=RED, ms=8, lw=2, label="h_KS per particle")
    ax.plot(d, [r["lambda_max"] for r in G["density_rows"]], "s--", color=BLUE, ms=6, lw=1.5, label="largest exponent")
    ax.set_xlabel("density (particles per unit area)"); ax.set_ylabel("rate (per unit time)")
    ax.set_title("Denser gas, faster entropic clock", fontsize=13.5)
    ax.legend(fontsize=10.5, loc="upper left")
    _tag(ax, "Model")
    fig.suptitle("G1 · An interacting, reversible gas: the entropy rate C becomes h_KS, measured from Lyapunov exponents",
                 x=0.02, ha="left", fontsize=16, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.79, wspace=0.27)
    return _finish(fig, path)


# ------------------------------------------------------------------ Q1
def _many_body(M, phi):
    C = np.array([[0, 1, 1, 1], [-1, 0, 1, -1], [-1, -1, 0, 1], [-1, 1, -1, 0]], float)
    U1 = C / math.sqrt(3)
    U = np.array([[1.0]])
    for _ in range(M):
        U = np.kron(U, U1)
    # contact interaction: phase e^{i phi} for every pair of particles on the same place
    idx = np.array(np.unravel_index(np.arange(4 ** M), [4] * M)).T
    pairs = np.zeros(4 ** M)
    for a in range(M):
        for b in range(a + 1, M):
            pairs += idx[:, a] == idx[:, b]
    W = np.exp(1j * phi * pairs)[:, None] * U
    return W, idx


def q1_gram(M, eps, N, phi=1.0):
    """Gram matrix of the history state with partial records of strength eps (0 none, 1 perfect).
    Record of particle m at tick j: |phi_a> = sqrt(1-eps)|blank> + sqrt(eps)|a>."""
    W, idx = _many_body(M, phi)
    d = 4 ** M
    same = np.ones((d, d))
    for m in range(M):
        same *= (1 - eps) + eps * (idx[:, m][:, None] == idx[:, m][None, :])
    psi0 = np.zeros(d, complex)
    # particles start on different places where possible (0, 1, 2, ...)
    psi0[np.ravel_multi_index([[m % 4] for m in range(M)], [4] * M)[0]] = 1
    rho = np.outer(psi0, psi0.conj())
    G = np.zeros((N + 1, N + 1), complex)
    blank = (1 - eps) ** (M / 2)
    Wp = [np.eye(d, dtype=complex)]
    for _ in range(N):
        Wp.append(W @ Wp[-1])
    for k in range(N + 1):
        if k > 0:
            rho = (W @ rho @ W.conj().T) * same
        for l in range(k, N + 1):
            G[k, l] = blank ** (l - k) * np.trace(Wp[l - k] @ rho)
            G[l, k] = np.conj(G[k, l])
    return G


def q1_many_body(Ms=(1, 2, 3, 4), N=30, eps_grid=None, phi=1.0, log=print):
    if eps_grid is None:
        eps_grid = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.4, 0.7, 1.0]
    rows = []
    for M in Ms:
        S = [_vn(q1_gram(M, e, N, phi)) for e in eps_grid]
        rows.append(dict(M=M, eps=eps_grid, entanglement=[round(s, 5) for s in S],
                         distinguishable_ticks=[round(math.exp(s), 3) for s in S]))
        log(f"  many-body M={M}: S(eps=0)={S[0]:.4f}, S(eps=1)={S[-1]:.4f}")
    # resolution: for M = 1, the overlap between ticks k and k+j decays like (1-eps)^j: ticks closer than
    # about 1/eps are not told apart. Measure the overlap decay length from the Gram matrix.
    dec = []
    for e in (0.01, 0.03, 0.1, 0.3):
        G = q1_gram(1, e, N, phi)
        o = [abs(G[0, j]) / abs(G[0, 0]) for j in range(0, N + 1, 2)]   # odd separations are orthogonal (U^2 = -I)
        dec.append(dict(eps=e, overlap=[round(float(v), 5) for v in o], law="overlap = (1 - eps)^(separation / 2)"))
    return dict(N=N, phi=phi, rows=rows, ln_N_plus_1=round(math.log(N + 1), 5), overlap_decay=dec)


def fig_q(path, Q):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    ax = axs[0]
    cols = [BLUE, ORANGE, AQUA, RED]
    for r, col in zip(Q["rows"], cols):
        e = np.array(r["eps"]); e = np.where(e == 0, 3e-4, e)
        ax.plot(e, r["distinguishable_ticks"], "o-", color=col, lw=2, ms=7,
                label=f"{r['M']} particle{'s' if r['M'] > 1 else ''}")
    ax.axhline(Q["N"] + 1, color=INK, ls="--", lw=1.2, label=f"every tick distinguishable ({Q['N'] + 1})")
    ax.set_xscale("log")
    ax.set_xlabel("record strength ε   (leftmost point: no records)"); ax.set_ylabel("distinguishable ticks, e^S")
    ax.set_title(f"Time sharpens as records sharpen ({Q['N']} ticks)", fontsize=14)
    ax.legend(fontsize=10.5, loc="upper left")
    _tag(ax, "Model")
    ax = axs[1]
    for d, col in zip(Q["overlap_decay"], cols):
        j = 2 * np.arange(len(d["overlap"]))
        ax.semilogy(j, np.maximum(d["overlap"], 1e-6), "o-", color=col, ms=5, lw=1.6, label=f"ε = {d['eps']}")
    ax.set_xlabel("ticks apart (even; odd separations are exactly orthogonal)"); ax.set_ylabel("overlap of the universe at the two ticks")
    ax.set_ylim(1e-3, 1.5)
    ax.set_title("Weak records: nearby ticks blur together", fontsize=14)
    ax.legend(fontsize=10.5, loc="lower left")
    _tag(ax, "Model")
    fig.suptitle("Q1 · A quantum many-body clock with partial records (Page–Wootters, 4-place cavities, contact interaction)",
                 x=0.02, ha="left", fontsize=16, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


def run_next(out="etime", log=print):
    t0 = time.perf_counter()
    J = lambda n: os.path.join(out, n)
    R = {}
    log("A1"); R["A1_closed_form_spread"] = a1_closed_form()
    log("A2"); R["A2_quantum_any_x"] = a2_quantum_any_x()
    fig_a(J("et10_analytic.jpg"), R["A1_closed_form_spread"], R["A2_quantum_any_x"])
    log("G1"); R["G1_interacting_gas"] = g1_gas(log=log); fig_g(J("et11_gas.jpg"), R["G1_interacting_gas"])
    log("Q1"); R["Q1_many_body_clock"] = q1_many_body(log=log); fig_q(J("et12_many_body.jpg"), R["Q1_many_body_clock"])
    R["seconds"] = round(time.perf_counter() - t0, 1)
    return R
