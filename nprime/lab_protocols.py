"""Lab protocols for the N Prime time studies that need an experiment.

Each function simulates the proposed experiment with realistic noise and a finite number of
runs, and returns what a lab should see and how many runs it needs to tell the prediction from
its null. Nothing here is a measurement; it is the expected outcome and the resolution needed.

  two_qubit_memory  quantum-uncertainty: a two-qubit clock with and without its memory
  photon_history    origin-of-time / record-time: global time with no local time, weak records
  trap_price        relativity-of-entropy: free-energy price of an instant, colloid in a trap
  analogue_unruh    relativity-of-entropy: a probe in an analogue thermal bath counts only while it relaxes
  height_shift      origin-of-time: entropy production rate vs height (size of the effect)

Run:  python -m nprime.lab_protocols   (writes docs/results/LP_lab_protocols.json and figures)
"""
from __future__ import annotations
import json, os
import numpy as np

LN2 = np.log(2.0)


def _S(rho):
    w = np.linalg.eigvalsh(rho)
    w = w[w > 1e-15]
    return float(-(w * np.log(w)).sum())


def _ptrace_A(rho):  # 2x2 x 2x2 -> rho_B
    r = rho.reshape(2, 2, 2, 2)
    return np.einsum('abac->bc', r)


def _ptrace_B(rho):
    r = rho.reshape(2, 2, 2, 2)
    return np.einsum('abcb->ac', r)


def _dephase_A(rho):
    """Time average of the clock A under H_A = w sigma_z / 2: kills A's energy coherences."""
    r = rho.reshape(2, 2, 2, 2).copy()
    r[0, :, 1, :] = 0
    r[1, :, 0, :] = 0
    return r.reshape(4, 4)


def counts(rho):
    """ln N_T with memory (= S(Delta rho_AB) - S(rho_AB) = H(E|B) - S(A|B)), the classical
    bound H(E|B), and ln N_T of the clock alone."""
    lnNT_AB = _S(_dephase_A(rho)) - _S(rho)
    rB = _ptrace_A(rho)
    HEB = _S(_dephase_A(rho)) - _S(rB)
    rA = _ptrace_B(rho)
    lnNT_A = _S(np.diag(np.diag(rA))) - _S(rA)
    SAB_cond = _S(rho) - _S(rB)
    return lnNT_AB, HEB, lnNT_A, SAB_cond


def werner(v):
    phi = np.zeros(4); phi[0] = phi[3] = 1 / np.sqrt(2)
    return v * np.outer(phi, phi) + (1 - v) * np.eye(4) / 4


def dephased_bell(p):
    """Bell state after pure dephasing of strength p on the clock (T2 noise): coherence x (1-p)."""
    phi = np.zeros(4); phi[0] = phi[3] = 1 / np.sqrt(2)
    r = np.outer(phi, phi); r[0, 3] *= (1 - p); r[3, 0] *= (1 - p)
    return r


def _tomo_sample(rho, shots, rng):
    """Two-qubit Pauli tomography with `shots` per setting (9 settings), linear inversion,
    then projection to the nearest physical state."""
    P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    est = np.zeros((4, 4), complex)
    exp = {}
    for a in range(1, 4):
        for b in range(1, 4):
            # eigenbasis of P[a] (x) P[b]; sample outcomes (+-1, +-1)
            wa, va = np.linalg.eigh(P[a]); wb, vb = np.linalg.eigh(P[b])
            V = np.kron(va, vb); probs = np.real(np.einsum('ij,jk,ki->i', V.conj().T, rho, V))
            probs = np.clip(probs, 0, None); probs /= probs.sum()
            n = rng.multinomial(shots, probs)
            ea = np.repeat(wa, 2); eb = np.tile(wb, 2)
            exp[(a, b)] = float((n * ea * eb).sum() / shots)
            exp[(a, 0)] = exp.get((a, 0), 0) + float((n * ea).sum() / shots) / 3
            exp[(0, b)] = exp.get((0, b), 0) + float((n * eb).sum() / shots) / 3
    exp[(0, 0)] = 1.0
    for (a, b), e in exp.items():
        est += e * np.kron(P[a], P[b]) / 4
    w, v = np.linalg.eigh(est)
    w = np.clip(w, 0, None); w /= w.sum()
    return (v * w) @ v.conj().T


def two_qubit_memory(seed=1):
    rng = np.random.default_rng(seed)
    vs = np.linspace(0, 1, 41)
    curve = [dict(v=float(v), **dict(zip(['lnNT_AB', 'HEB', 'lnNT_A', 'S_A_given_B'], counts(werner(v))))) for v in vs]
    # visibility where the count with memory beats the classical bound (S(A|B) < 0)
    from scipy.optimize import brentq
    v_star = brentq(lambda v: counts(werner(v))[3], 0.3, 0.999)
    ps = np.linspace(0, 1, 21)
    deph = [dict(p=float(p), **dict(zip(['lnNT_AB', 'HEB', 'lnNT_A', 'S_A_given_B'], counts(dephased_bell(p))))) for p in ps]
    # finite-shot resolution: shots per setting needed to show lnNT_AB - HEB > 0 at 3 sigma
    shots_needed = {}
    for v in (0.95, 0.9, 0.85, 0.8):
        rho = werner(v)
        for shots in (100, 300, 1000, 3000, 10000, 30000):
            gaps = []
            for _ in range(200):
                r = _tomo_sample(rho, shots, rng)
                a, h, _, _ = counts(r)
                gaps.append(a - h)
            g = np.array(gaps)
            if g.mean() > 3 * g.std():
                shots_needed[str(v)] = dict(shots_per_setting=shots, mean_gap=float(g.mean()), sd=float(g.std()),
                                            true_gap=float(-counts(rho)[3]))
                break
    return dict(curve=curve, v_star=float(v_star), dephasing=deph, shots_needed=shots_needed,
                ideal=dict(zip(['lnNT_AB', 'HEB', 'lnNT_A', 'S_A_given_B'], counts(werner(1.0)))))


def photon_history(eps_list=(0.0, 0.02, 0.05, 0.1, 0.2), N=4, M_max=12):
    """Record-time P1: clock-system entanglement E = ln[1 + N(1-(1-eps)^M)] for an N-tick
    history state with a weak record of strength eps at each of M ticks; plus the two-photon
    'global time, no local time' check (each photon alone tells 1 moment, the pair 2)."""
    out = {}
    for eps in eps_list:
        out[str(eps)] = [float(np.log(1 + N * (1 - (1 - eps) ** M))) for M in range(M_max + 1)]
    # two photons (|HH> + e^{i phi}|VV>)/sqrt2, phi = 0 or pi: local states identical, global orthogonal
    a = np.array([1, 0, 0, 1]) / np.sqrt(2); b = np.array([1, 0, 0, -1]) / np.sqrt(2)
    ra, rb = np.outer(a, a), np.outer(b, b)
    local_same = bool(np.allclose(_ptrace_B(ra), _ptrace_B(rb)) and np.allclose(_ptrace_A(ra), _ptrace_A(rb)))
    lnNT_pair = _S((ra + rb) / 2) - 0.5 * (_S(ra) + _S(rb))
    return dict(N=N, entanglement=out, local_states_identical=local_same, lnNT_pair=float(lnNT_pair),
                lnNT_each=0.0, visibility_for_half_nat=None)


def trap_price(n_traj=2000, seed=2):
    """Overdamped colloid in a harmonic trap, released from x0 (in units of the equilibrium
    width sigma). ln N_T = I(t; x) for t uniform on [0, T]; bound = beta <F(rho_t) - F_eq>
    = <x0^2 e^{-2t/tau} / 2>. Finite-sample estimate from n_traj trajectories sampled at 50 times."""
    rng = np.random.default_rng(seed)
    rows = []
    for x0 in (1.0, 2.0, 3.0, 5.0):
        for T in (0.5, 1.0, 2.0, 4.0):
            ts = np.linspace(0, T, 50)
            mu = x0 * np.exp(-ts)
            # exact: mixture of N(mu_t, 1) over t uniform
            xs = np.linspace(mu.min() - 8, mu.max() + 8, 4000); dx = xs[1] - xs[0]
            dens = np.exp(-(xs[None, :] - mu[:, None]) ** 2 / 2) / np.sqrt(2 * np.pi)
            mix = dens.mean(0)
            Hmix = -np.sum(mix * np.log(mix + 1e-300)) * dx
            I = Hmix - 0.5 * np.log(2 * np.pi * np.e)
            bound = float(np.mean(mu ** 2 / 2))
            # finite sample: plug-in estimate with a 1D kernel density, n_traj per time point
            samp = mu[:, None] + rng.standard_normal((50, n_traj // 50 + 1))
            allx = samp.ravel()
            h = 1.06 * allx.std() * len(allx) ** -0.2
            kde = lambda q: np.exp(-(q[:, None] - allx[None, :]) ** 2 / (2 * (1 + h * h) )).mean(1) / np.sqrt(2 * np.pi * (1 + h * h))
            Ihat = float(np.mean(-np.log(kde(allx[::7]))) - 0.5 * np.log(2 * np.pi * np.e))
            rows.append(dict(x0=x0, T_over_tau=T, lnNT=float(I), bound=bound, ratio=float(I / bound), lnNT_finite_sample=Ihat))
    return rows


def analogue_unruh(betas=(0.5, 1.0, 2.0, 4.0)):
    """Two-level probe (gap w) coupled to an analogue bath at temperature 1/beta, started in its
    ground state, relaxing at rate gamma; window T = 5/gamma. ln N_T = I(t; state) (a Holevo
    quantity, states are diagonal) against beta <F - F_eq> = <D(p_t || p_eq)>. Started in
    equilibrium both are 0."""
    out = []
    for b in betas:
        peq = 1 / (1 + np.exp(b))  # excited population
        ts = np.linspace(0, 5, 400)
        pe = peq * (1 - np.exp(-ts))
        H = lambda p: -(p * np.log(np.clip(p, 1e-300, 1)) + (1 - p) * np.log(np.clip(1 - p, 1e-300, 1)))
        I = H(pe.mean()) - H(pe).mean()
        D = np.mean(pe * np.log(np.clip(pe, 1e-300, 1) / peq) + (1 - pe) * np.log((1 - pe) / (1 - peq)))
        out.append(dict(beta_w=b, lnNT=float(I), bound=float(D), N_T=float(np.exp(I))))
    return out


def height_shift():
    g, c = 9.80665, 299792458.0
    per_m = g / c ** 2
    return dict(fractional_shift_per_metre=per_m, at_1m=per_m, at_33cm=per_m * 0.33, at_1km=per_m * 1e3,
                best_entropy_production_precision=1e-3,
                orders_short=float(np.log10(1e-3 / per_m)),
                optical_clock_resolution='1 mm (Bothwell et al., Nature 2022): frequency, not entropy production')


def run(out='docs/results/LP_lab_protocols.json', figdir='docs/figures/lab_protocols'):
    res = dict(two_qubit_memory=two_qubit_memory(), photon_history=photon_history(), trap_price=trap_price(),
               analogue_unruh=analogue_unruh(), height_shift=height_shift())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    figs(res, figdir)
    return res


def figs(res, figdir):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    q = res['two_qubit_memory']; v = [r['v'] for r in q['curve']]
    ax[0].plot(v, [r['lnNT_AB'] for r in q['curve']], label='clock + memory, ln $N_T^{A|B}$')
    ax[0].plot(v, [r['HEB'] for r in q['curve']], '--', label='classical bound $H(E|B)$')
    ax[0].plot(v, [r['lnNT_A'] for r in q['curve']], ':', label='clock alone')
    ax[0].axvline(q['v_star'], color='grey', lw=.6)
    ax[0].set_xlabel('Bell-state visibility v'); ax[0].set_ylabel('nats'); ax[0].legend(fontsize=7); ax[0].set_title('a. Two-qubit clock with memory')
    ph = res['photon_history']
    for eps, ys in ph['entanglement'].items():
        ax[1].plot(range(len(ys)), ys, marker='.', label=f'ε = {eps}')
    ax[1].set_xlabel('weak records per tick M'); ax[1].set_ylabel('clock–system entanglement (nats)'); ax[1].legend(fontsize=7); ax[1].set_title('b. Photon history state (P1)')
    tp = res['trap_price']
    for x0 in (1.0, 2.0, 3.0, 5.0):
        rr = [r for r in tp if r['x0'] == x0]
        ax[2].plot([r['T_over_tau'] for r in rr], [r['ratio'] for r in rr], marker='o', label=f'$x_0$ = {x0:g}σ')
    ax[2].set_xlabel('window T / τ'); ax[2].set_ylabel('ln $N_T$ / free-energy bound'); ax[2].set_ylim(0, 1.05); ax[2].legend(fontsize=7); ax[2].set_title('c. Colloid in a trap')
    fig.tight_layout(); fig.savefig(f'{figdir}/lp_protocols.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    r = run()
    q = r['two_qubit_memory']
    print('v*', q['v_star'], 'ideal', q['ideal'], q['shots_needed'])
    print(r['photon_history']['lnNT_pair'], r['photon_history']['local_states_identical'])
    for x in r['trap_price']: print(x)
    print(r['analogue_unruh']); print(r['height_shift'])
