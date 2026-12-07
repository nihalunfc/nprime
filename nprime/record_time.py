"""Study T1c: record time, a candidate definition of time from entropy and records, and Loschmidt's paradox.

Author: Nihal Vellaramkallingal Sulaiman. Builds on studies T1 and T1b (entropic_time.py, entropic_next.py).

Definition (record time). In a Page-Wootters history state with N + 1 clock readings, the elapsed time is the
number of distinguishable instants minus one, T = exp(E) - 1, where E is the clock-universe entanglement.

``nprime rtime --out DIR`` (about 1 minute) runs:

* R1 the record-probability law: if tick k leaves a record that differs from blank with probability
     p = 1 - |<blank|record>|^2 (p = 1 - (1 - eps)^M for M fragments of strength eps), then
     exp(E) ~= 1 + sum_k p_k. For equal p this is exact as N -> infinity (Szego: the Gram matrix is the
     Kac-Murdock-Szego Toeplitz matrix with symbol the Poisson kernel, and (1/2pi) int P_r ln P_r = -ln(1 - r^2)).
* R2 a physical collision model: a qubit "system" meets M fresh environment qubits per tick through
     exp(-i theta sigma_z (x) sigma_y); built state by state, it reproduces R1 with p = 1 - cos^(2M) theta.
* R3 heterogeneous record strengths: exp(E) against 1 + sum p_k.
* L1 Loschmidt, classical: a bit-reversible gas, a collision log as records, exact velocity reversal.
     The gas returns exactly and its coarse-grained entropy falls back; the record log keeps growing.
     Records that act back on the gas (a kick of 1 integer unit per recorded collision) make the reversal
     fail exponentially (Lyapunov).
* L2 Loschmidt, quantum: forward ticks with partial records, then the exact inverse dynamics on the system.
     Echo fidelity = (1 - p)^n exactly; record entropy and record time never decrease under any operation on
     the system alone. Undoing them means erasing the records, at >= k T ln 2 per bit.
"""
from __future__ import annotations

import json
import lzma
import math
import os
import time

import numpy as np

from .explained import _plt as _plt_dark, _finish, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from .arrow import _tag, SC, _run_gas, gas_init, gas_entropy


def _vn(G):
    G = (G + G.conj().T) / 2
    ev = np.linalg.eigvalsh(G / np.trace(G).real)
    ev = ev[ev > 1e-13]
    return float(-(ev * np.log(ev)).sum())


def gram_from_overlaps(q):
    """Gram matrix of a history state in which tick k (k = 1..N) leaves a record whose overlap with blank is q_k
    and the system itself carries no information about time: G_kl = prod_{j between} q_j."""
    c = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(q, 1e-300)))])
    return np.exp(-np.abs(c[:, None] - c[None, :]))


def instants(q):
    return math.exp(_vn(gram_from_overlaps(np.asarray(q, float))))


# ------------------------------------------------------------------ R1
def r1_law(Ns=(30, 100, 400), ps=None):
    if ps is None:
        ps = np.logspace(-3, 0, 19)[:-1].tolist() + [0.99]
        ps = sorted(set(ps) | set(np.round(np.linspace(0.01, 0.99, 99), 4).tolist()))
    rows = []
    for N in Ns:
        for p in ps:
            e = instants(np.full(N, math.sqrt(1 - p)))
            rows.append(dict(N=N, p=round(float(p), 5), instants=round(e, 4), law=round(1 + N * p, 4),
                             rel_err=round(abs(e - (1 + N * p)) / e, 5)))
    worst = {N: max(r["rel_err"] for r in rows if r["N"] == N and r["p"] >= 10 / N) for N in Ns}
    return dict(rows=rows, worst_rel_err_when_Np_ge_10=worst,
                law="exp(E) ~= 1 + N p,  p = 1 - (1 - eps)^M = 1 - |<blank|record>|^2",
                asymptotic_proof="Gram = KMS Toeplitz r^|k-l|, r^2 = 1 - p; symbol Poisson kernel P_r; "
                                 "Szego: E - ln(N+1) -> -(1/2pi) int P_r ln P_r = ln(1 - r^2) = ln p")


# ------------------------------------------------------------------ R2
def collision_history(theta, M, N, omega=0.0):
    """Explicit history states: qubit system (starts in |0>) with internal precession exp(-i omega sigma_x / 2)
    per tick, then M fresh environment qubits, each through exp(-i theta sigma_z (x) sigma_y)."""
    sz = np.array([1.0, -1.0])
    nq = 1 + N * M
    psi = np.zeros(2 ** nq, complex)
    psi[0] = 1.0                                           # system |0> (most significant qubit), env all |0>
    Ux = np.array([[math.cos(omega / 2), -1j * math.sin(omega / 2)], [-1j * math.sin(omega / 2), math.cos(omega / 2)]])
    states = [psi.copy()]
    for k in range(N):
        st = psi.reshape(2, -1)
        st = Ux @ st
        psi = st.reshape(-1)
        for m in range(M):
            q = 1 + k * M + m                                  # environment qubit index (from the top)
            st = psi.reshape(2, 2 ** (q - 1), 2, 2 ** (nq - q - 1))
            new = np.zeros_like(st)
            for s in range(2):
                c, sn = math.cos(theta), math.sin(theta) * sz[s]
                # exp(-i theta s sigma_y) on |0>,|1>: [[cos, -s sin],[s sin, cos]]
                new[s, :, 0, :] = c * st[s, :, 0, :] - sn * st[s, :, 1, :]
                new[s, :, 1, :] = sn * st[s, :, 0, :] + c * st[s, :, 1, :]
            psi = new.reshape(-1)
        states.append(psi.copy())
    A = np.array(states)
    return A.conj() @ A.T


def r2_collisions(N=8, thetas=(0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.2, 1.5707963), Ms=(1, 2)):
    rows = []
    for M in Ms:
        n = N if M == 1 else 6
        for th in thetas:
            G = collision_history(th, M, n)
            q = math.cos(th) ** M
            Gk = gram_from_overlaps(np.full(n, q))
            p = 1 - math.cos(th) ** (2 * M)
            rows.append(dict(M=M, N=n, theta=round(th, 4), p=round(p, 5), instants=round(math.exp(_vn(G)), 5),
                             gram_matches_kms=bool(np.allclose(np.abs(G), Gk, atol=1e-10)),
                             law=round(1 + n * p, 5)))
    dyn = []
    for om in (0.0, 0.5, 1.0, 2.0):
        for th in (0.0, 0.1, 0.3, 0.8):
            G = collision_history(th, 1, 8, omega=om)
            dyn.append(dict(omega=om, theta=th, p=round(math.sin(th) ** 2, 4), instants=round(math.exp(_vn(G)), 4),
                            law=round(1 + 8 * math.sin(th) ** 2, 4)))
    return dict(rows=rows, with_internal_dynamics=dyn)


# ------------------------------------------------------------------ R3
def r3_heterogeneous(trials=40, N=200, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(trials):
        a = rng.uniform(0.1, 3.0); b = rng.uniform(0.5, 8.0)
        p = np.minimum(rng.beta(a, b, N), 0.999)
        e = instants(np.sqrt(1 - p))
        rows.append(dict(sum_p=round(float(p.sum()), 3), instants=round(e, 3)))
    r = np.array([[x["sum_p"] + 1, x["instants"]] for x in rows])
    return dict(rows=rows, mean_ratio=round(float(np.mean(r[:, 1] / r[:, 0])), 4),
                min_ratio=round(float(np.min(r[:, 1] / r[:, 0])), 4), max_ratio=round(float(np.max(r[:, 1] / r[:, 0])), 4))


# ------------------------------------------------------------------ R4 continuous time
def r4_continuum(Gts=(0.1, 0.5, 1.0, 2.0, 5.0, 20.0), N=3000):
    """Coherence that decays as exp(-Gamma |t - t'|) (dephasing rate Gamma), sampled at N ticks:
    p = 1 - exp(-2 Gamma t / N), so 1 + N p -> 1 + 2 Gamma t. Record time runs at twice the dephasing rate."""
    rows = []
    for Gt in Gts:
        e = instants(np.full(N, math.exp(-Gt / N)))
        rows.append(dict(gamma_t=Gt, instants=round(e, 4), law=1 + 2 * Gt, rel_err=round(abs(e - 1 - 2 * Gt) / e, 4)))
    return dict(N=N, rows=rows, law="exp(E) ~= 1 + 2 Gamma t")


# ------------------------------------------------------------------ L1 classical Loschmidt
def _contacts(X, L):
    x = X.astype(float) / SC
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    i, j = np.nonzero(np.triu(d < 1.0, 1))
    return i, j


def _segmented(Xp, X, L, dt, steps, every, kick, log, rng):
    """Run the integer gas in blocks of `every` steps; after each block record the contacts (the records)
    and, if kick > 0, nudge each recorded particle by +-kick integer units (back-action of recording)."""
    frames = []
    buf = np.zeros((1,) + X.shape, np.int64)
    for b in range(steps // every):
        frames.append(X.copy())
        i, j = _contacts(X, L)
        for a, c in zip(i, j):
            log.append((len(log), int(a), int(c)))
        if kick and len(i):
            idx = np.unique(np.concatenate([i, j]))
            X = X.copy(); X[idx, 0] += kick * rng.choice([-1, 1], size=len(idx))
        Xp, X = _run_gas(Xp, X, L, dt * dt, every, every, buf)
    frames.append(X.copy())
    return Xp, X, np.array(frames)


def _log_bits(log):
    if not log:
        return 0.0
    raw = np.array([(a, b) for _, a, b in log], np.uint16).tobytes()
    return 8.0 * len(lzma.compress(raw, preset=9))


def l1_classical(L=20.0, dt=0.01, every=10, steps=2000, kicks=(0, 1, 4, 16), seed=0):
    out = {}
    curves = {}
    for kick in kicks:
        rng = np.random.default_rng(seed)
        Xp0, X0 = gas_init(L)
        log = []
        Xp, X, F1 = _segmented(Xp0, X0, L, dt, steps, every, kick, log, rng)
        n_fwd = len(log)
        bits_fwd = _log_bits(log)
        # Loschmidt: reverse every velocity exactly (swap the two time slices)
        Xp2, X2, F2 = _segmented(X, Xp, L, dt, steps, every, kick, log, rng)
        miss = float(np.sqrt(((X2 - Xp0).astype(float) ** 2).sum(1)).mean() / SC)
        S = np.concatenate([gas_entropy(F1, L, 6), gas_entropy(F2, L, 6)])
        out[str(kick)] = dict(kick_units=kick, kick_diameters=kick / SC, records_forward=n_fwd, records_total=len(log),
                              record_bits_forward=round(bits_fwd), record_bits_total=round(_log_bits(log)),
                              mean_return_error_diameters=round(miss, 6),
                              entropy_start=round(float(S[0]), 4), entropy_turn=round(float(S[len(F1) - 1]), 4),
                              entropy_end=round(float(S[-1]), 4))
        curves[kick] = dict(S=S, n1=len(F1))
    return out, curves


def l1_record_curve(L=20.0, dt=0.01, every=10, steps=2000):
    """Records written per frame through forward run and exact reversal (no back-action)."""
    Xp0, X0 = gas_init(L)
    rng = np.random.default_rng(0)
    cum = [0]
    log = []
    Xp, X = Xp0, X0
    buf = np.zeros((1,) + X.shape, np.int64)
    for phase in range(2):
        if phase == 1:
            Xp, X = X, Xp
        for b in range(steps // every):
            i, j = _contacts(X, L)
            for a, c in zip(i, j):
                log.append((len(log), int(a), int(c)))
            cum.append(len(log))
            Xp, X = _run_gas(Xp, X, L, dt * dt, every, every, buf)
    return np.array(cum)


# ------------------------------------------------------------------ L2 quantum Loschmidt
def l2_quantum(n=6, eps_list=(0.0, 0.05, 0.2, 0.5, 1.0)):
    """4-place quantum cavity U = C4/sqrt(3); each forward tick writes a partial record |phi_a> =
    sqrt(1-eps)|b> + sqrt(eps)|a>. Then the exact inverse U^-1 is applied n times to the particle only."""
    C = np.array([[0, 1, 1, 1], [-1, 0, 1, -1], [-1, -1, 0, 1], [-1, 1, -1, 0]], float)
    U = C / math.sqrt(3)
    d = 4
    rows = []
    for eps in eps_list:
        shape = [d] + [d + 1] * n
        st = np.zeros(shape, complex)
        st[(0,) + (d,) * n] = 1
        for k in range(n):
            st = np.tensordot(U, st, axes=([1], [0]))
            new = np.zeros_like(st)
            for pos in range(d):
                src = [pos] + [slice(None)] * n; src[k + 1] = d
                dst_b = list(src)
                dst_a = [pos] + [slice(None)] * n; dst_a[k + 1] = pos
                new[tuple(dst_b)] += math.sqrt(1 - eps) * st[tuple(src)]
                new[tuple(dst_a)] += math.sqrt(eps) * st[tuple(src)]
            st = new
        # record entropy (records measured in the place basis, blank included): the Shannon entropy of the
        # read-out records, i.e. the erasure cost once the records have decohered into classical bits
        rec = (np.abs(st) ** 2).sum(0).ravel(); rec = rec[rec > 1e-15]
        H_rec = float(-(rec * np.log(rec)).sum())
        # von Neumann entropy of the record registers = entropy of the particle (global state is pure):
        # the Landauer minimum for erasing the quantum records, <= ln d
        M = st.reshape(d, -1); lam = np.linalg.eigvalsh(M @ M.conj().T); lam = lam[lam > 1e-14]
        S_vn = float(-(lam * np.log(lam)).sum())
        # perfect Loschmidt reversal of the particle alone
        for _ in range(n):
            st = np.tensordot(U.conj().T, st, axes=([1], [0]))
        psi0 = np.zeros(shape, complex); psi0[(0,) + (d,) * n] = 1
        F = abs(np.vdot(psi0.ravel(), st.ravel())) ** 2
        # system purity after echo: particle back at place 0 only if records are blank
        rho = np.tensordot(st, st.conj(), axes=(list(range(1, n + 1)), list(range(1, n + 1))))
        p0 = float(rho[0, 0].real)
        rows.append(dict(eps=eps, ticks=n, echo_fidelity=round(F, 8), predicted=round((1 - eps) ** n, 8),
                         prob_particle_back=round(p0, 6), record_entropy_nats=round(H_rec, 5),
                         erasure_heat_kT_classical_records=round(H_rec, 5),
                         record_entropy_vn_nats=round(S_vn, 5), erasure_heat_kT_min=round(S_vn, 5)))
    return dict(rows=rows)


# ------------------------------------------------------------------ R5 ticks without records
def r5_dilution(n=6, idle=(0, 1, 3, 6, 20), p=1.0):
    """n ticks with records of probability p, then ticks that leave no record (the system idles or is reversed
    with no new records). Record time of the whole history is an average over its instants, so it falls when
    record-free ticks are appended, although no record is removed."""
    rows = []
    for m in idle:
        q = np.concatenate([np.full(n, math.sqrt(1 - p)), np.ones(m)])
        rows.append(dict(record_ticks=n, idle_ticks=m, record_time=round(instants(q) - 1, 4)))
    return dict(rows=rows, note="T = e^E - 1 is not monotone in the length of the history; the record count is")


# ------------------------------------------------------------------ figures (site, dark)
def fig_r(path, R1, R2, R3):
    plt = _plt_dark()
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.8), dpi=100)
    ax = axs[0]
    cols = {30: BLUE, 100: ORANGE, 400: AQUA}
    for N, c in cols.items():
        rr = [r for r in R1["rows"] if r["N"] == N]
        ax.loglog([r["p"] for r in rr], [r["instants"] for r in rr], "o", color=c, ms=6, label=f"{N} ticks: computed")
        pp = np.logspace(-3, 0, 100)
        ax.loglog(pp, 1 + N * pp, color=c, lw=1.2, ls="--")
    ax.plot([], [], color=INK, ls="--", label="law: 1 + N·p")
    ax.set_xlabel("probability that a tick leaves a record, p"); ax.set_ylabel("distinguishable instants, e^E")
    ax.set_title("Time counts records: e^E ≈ 1 + N p", fontsize=14)
    ax.legend(fontsize=10, loc="upper left")
    _tag(ax, "Proven")
    ax = axs[1]
    for M, c in ((1, BLUE), (2, ORANGE)):
        rr = [r for r in R2["rows"] if r["M"] == M]
        ax.plot([r["p"] for r in rr], [r["instants"] for r in rr], "o", color=c, ms=8, label=f"{M} environment qubit{'s' if M > 1 else ''} per tick")
        pp = np.linspace(0, 1, 50)
        ax.plot(pp, 1 + rr[0]["N"] * pp, color=c, lw=1.2, ls="--")
    ax.set_xlabel("p = 1 − cos^(2M) θ  (interaction strength θ)"); ax.set_ylabel("distinguishable instants, e^E")
    ax.set_title("A real collision model obeys the law", fontsize=14)
    ax.legend(fontsize=10, loc="upper left")
    _tag(ax, "Proven")
    ax = axs[2]
    x = [r["sum_p"] + 1 for r in R3["rows"]]; y = [r["instants"] for r in R3["rows"]]
    ax.plot(x, y, "o", color=RED, ms=6, label="records of mixed strengths (40 universes)")
    m = max(x) * 1.05
    ax.plot([0, m], [0, m], color=INK, ls="--", lw=1.2, label="1 + Σ p")
    ax.set_xlabel("1 + Σ p (expected number of records + 1)"); ax.set_ylabel("distinguishable instants, e^E")
    ax.set_title(f"Mixed strengths: within {100 * (1 - R3['min_ratio']):.0f}% (just below)", fontsize=14)
    ax.legend(fontsize=10, loc="upper left")
    _tag(ax, "Model")
    fig.suptitle("R1–R3 · Record time: the number of distinguishable instants is the expected number of records",
                 x=0.02, ha="left", fontsize=16.5, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.79, wspace=0.27)
    return _finish(fig, path)


def fig_l(path, L1, curves, cum, L2):
    plt = _plt_dark()
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.8), dpi=100)
    ax = axs[0]
    c0 = curves[0]
    t = np.arange(len(c0["S"])) * 0.1
    ax.plot(t, c0["S"], color=BLUE, lw=2, label="coarse-grained entropy of the gas")
    ax.axvline(t[c0["n1"] - 1], color=FAINT, ls="--")
    ax.set_xlabel("time (gas units); velocities reversed at the dashed line"); ax.set_ylabel("gas entropy (units of k)", color=BLUE)
    ax2 = ax.twinx()
    ax2.plot(np.arange(len(cum)) * 0.1, cum, color=ORANGE, lw=2, label="records written (collision log)")
    ax2.set_ylabel("records written", color=ORANGE)
    ax2.spines["right"].set_visible(True)
    ax.set_title("Reversed: gas returns, records keep growing", fontsize=14)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=10, loc="lower center")
    _tag(ax, "Proven")
    ax = axs[1]
    for k, c in zip(sorted(curves), (BLUE, ORANGE, AQUA, RED)):
        S = curves[k]["S"]
        lab = "no back-action (exact return)" if k == 0 else f"each record nudges by {k} unit{'s' if k > 1 else ''} ({k / SC:.0e} diam.)"
        ax.plot(np.arange(len(S)) * 0.1, S, color=c, lw=1.8, label=lab)
    ax.axvline(t[c0["n1"] - 1], color=FAINT, ls="--")
    ax.set_xlabel("time; reversal at the dashed line"); ax.set_ylabel("gas entropy (units of k)")
    ax.set_title("Records that touch the gas spoil the return", fontsize=14)
    ax.legend(fontsize=9.5, loc="lower center")
    _tag(ax, "Proven")
    ax = axs[2]
    eps = [r["eps"] for r in L2["rows"]]
    ax.plot(eps, [r["echo_fidelity"] for r in L2["rows"]], "o", color=AQUA, ms=10, label="echo fidelity (computed)")
    ee = np.linspace(0, 1, 50)
    n = L2["rows"][0]["ticks"]
    ax.plot(ee, (1 - ee) ** n, color=INK, ls="--", label=f"(1 − p)^{n}")
    ax.plot(eps, [r["prob_particle_back"] for r in L2["rows"]], "s", color=ORANGE, ms=8, label="particle back at its start")
    ax.set_xlabel("record strength p per tick"); ax.set_ylabel("probability")
    ax.set_title(f"Quantum: exact reversal of the particle ({n} ticks)", fontsize=14)
    ax.legend(fontsize=10, loc="upper right")
    _tag(ax, "Proven")
    fig.suptitle("L1–L2 · Loschmidt's paradox: reversible laws, irreversible record time",
                 x=0.02, ha="left", fontsize=16.5, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.79, wspace=0.5)
    return _finish(fig, path)


def run(out="rtime", log=print):
    t0 = time.perf_counter()
    os.makedirs(out, exist_ok=True)
    J = lambda n: os.path.join(out, n)
    R = {}
    log("R1"); R["R1_law"] = r1_law()
    log("R2"); R["R2_collision_model"] = r2_collisions()
    log("R3"); R["R3_heterogeneous"] = r3_heterogeneous()
    log("R4"); R["R4_continuum"] = r4_continuum()
    log("R5"); R["R5_dilution"] = r5_dilution()
    fig_r(J("rt01_record_law.jpg"), R["R1_law"], R["R2_collision_model"], R["R3_heterogeneous"])
    log("L1"); R["L1_classical_loschmidt"], curves = l1_classical()
    cum = l1_record_curve()
    R["L1_classical_loschmidt"]["records_monotone"] = bool(np.all(np.diff(cum) >= 0))
    log("L2"); R["L2_quantum_loschmidt"] = l2_quantum()
    fig_l(J("rt02_loschmidt.jpg"), R["L1_classical_loschmidt"], curves, cum, R["L2_quantum_loschmidt"])
    R["seconds"] = round(time.perf_counter() - t0, 1)
    with open(J("results.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    return R


# ------------------------------------------------------------------ paper figures (light, vector)
def paper_figs(out, R=None, log=print):
    from .paper_etime import _plt, _panel, C1, C2, C3, C4, K
    os.makedirs(out, exist_ok=True)
    if R is None:
        R = dict(R1_law=r1_law(), R2_collision_model=r2_collisions(), R3_heterogeneous=r3_heterogeneous(),
                 R4_continuum=r4_continuum(), L2_quantum_loschmidt=l2_quantum())
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
    ax = axs[0]
    for N, c in ((30, C1), (100, C2), (400, C3)):
        rr = [r for r in R["R1_law"]["rows"] if r["N"] == N]
        ax.loglog([r["p"] for r in rr], [r["instants"] for r in rr], "o", ms=2.5, color=c, label=f"$N={N}$")
        pp = np.logspace(-3, 0, 60); ax.loglog(pp, 1 + N * pp, color=c, lw=0.8)
    ax.set_xlabel("record probability $p$"); ax.set_ylabel(r"$e^{E}$"); ax.legend(loc="upper left"); _panel(ax, "(a)")
    ax = axs[1]
    for M, c in ((1, C1), (2, C2)):
        rr = [r for r in R["R2_collision_model"]["rows"] if r["M"] == M]
        ax.plot([r["p"] for r in rr], [r["instants"] for r in rr], "o", ms=3, color=c, label=f"$M={M}$, $N={rr[0]['N']}$")
        pp = np.linspace(0, 1, 30); ax.plot(pp, 1 + rr[0]["N"] * pp, color=c, lw=0.8)
    ax.set_xlabel(r"$p=1-\cos^{2M}\theta$"); ax.set_ylabel(r"$e^{E}$"); ax.legend(loc="upper left"); _panel(ax, "(b)")
    ax = axs[2]
    rr = R["R4_continuum"]["rows"]
    g = [r["gamma_t"] for r in rr]
    ax.loglog(g, [r["instants"] - 1 for r in rr], "o", ms=3, color=C4, label=r"$e^{E}-1$")
    gg = np.logspace(-1, 1.4, 30); ax.loglog(gg, 2 * gg, color=K, lw=0.8, ls="--", label=r"$2\Gamma t$")
    x = [r["sum_p"] + 1 for r in R["R3_heterogeneous"]["rows"]]
    ax.set_xlabel(r"$\Gamma t$"); ax.set_ylabel("record time $T$"); ax.legend(loc="upper left"); _panel(ax, "(c)")
    fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(out, "fig1_record_law.pdf")); plt.close(fig)

    L1, curves = l1_classical()
    cum = l1_record_curve()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
    ax = axs[0]
    S = curves[0]["S"]; t = np.arange(len(S)) * 0.1
    ax.plot(t, S, color=C1, label="gas entropy")
    ax.axvline(t[curves[0]["n1"] - 1], color=K, lw=0.5, ls=":")
    ax2 = ax.twinx(); ax2.plot(np.arange(len(cum)) * 0.1, cum / 1000, color=C2, label=r"records ($10^3$)")
    ax2.spines["right"].set_visible(True); ax2.tick_params(labelsize=7)
    ax.set_xlabel("time"); ax.set_ylabel(r"$S/k_B$")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc="lower center"); _panel(ax, "(a)")
    ax = axs[1]
    for k, c in zip(sorted(curves), (C1, C2, C3, C4)):
        S = curves[k]["S"]; ax.plot(np.arange(len(S)) * 0.1, S, color=c, lw=0.9, label=("exact" if k == 0 else f"kick {k}"))
    ax.axvline(t[curves[0]["n1"] - 1], color=K, lw=0.5, ls=":")
    ax.set_xlabel("time"); ax.set_ylabel(r"$S/k_B$"); ax.legend(loc="lower center", ncol=2, fontsize=6.5); _panel(ax, "(b)")
    ax = axs[2]
    rr = R["L2_quantum_loschmidt"]["rows"]; n = rr[0]["ticks"]
    ax.plot([r["eps"] for r in rr], [r["echo_fidelity"] for r in rr], "o", ms=3, color=C3, label="echo fidelity")
    ee = np.linspace(0, 1, 40); ax.plot(ee, (1 - ee) ** n, color=K, lw=0.8, ls="--", label=f"$(1-p)^{n}$")
    ax.plot([r["eps"] for r in rr], [r["prob_particle_back"] for r in rr], "s", ms=3, color=C2, label="particle at start")
    ax.set_xlabel("record probability $p$"); ax.set_ylabel("probability"); ax.legend(loc="upper right"); _panel(ax, "(c)")
    fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(out, "fig2_loschmidt.pdf")); plt.close(fig)
    return R
