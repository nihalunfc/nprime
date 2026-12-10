"""Phase 6: constants under other conditions (temperature, density, gravity at the Planck scale).

Coupling "constants" depend on the energy scale Q at which they are probed. Temperature T enters
through the thermal scale Q ~ 2 pi T (the lowest Matsubara frequency), and quark density through
the quark chemical potential, Q ~ mu_q. Gravity's dimensionless strength at energy E is
alpha_G(E) = (E / E_P)^2 with the Planck energy E_P = 1.22089e19 GeV.
All gauge running is one-loop (GUT-normalised alpha_1; alpha_s with quark-mass thresholds
below m_Z), so numbers are estimates at the 10-20% level for alpha_s at a few GeV and below.
    python -m nprime.constants_conditions OUTDIR -> conditions.json + c09_conditions.png
"""
import json, math, os, sys
import numpy as np

MZ, EP = 91.1880, 1.22089e19
KB_GEV = 8.617333262e-14          # GeV per kelvin
A_EM, S2, A3 = 1 / 127.951, 0.23122, 0.1180
B_SM = np.array([41 / 10, -19 / 6, -7.0])


def inv_gauge(Q):
    inv0 = np.array([(3 / 5) * (1 - S2) / A_EM, S2 / A_EM, 1 / A3])
    return inv0 - B_SM / (2 * math.pi) * math.log(Q / MZ)


def alpha_s(Q):
    """One-loop alpha_s with thresholds at m_b = 4.18 and m_c = 1.27 GeV (and m_t above m_Z)."""
    def step(a, Q0, Q1, nf):
        b0 = 11 - 2 * nf / 3
        return 1 / (1 / a + b0 / (2 * math.pi) * math.log(Q1 / Q0))
    if Q >= MZ:
        return 1 / inv_gauge(Q)[2]
    a = A3; Qc = MZ
    for m, nf in ((4.18, 5), (1.27, 4), (0.0, 3)):
        lo = max(Q, m)
        a = step(a, Qc, lo, nf); Qc = lo
        if Q >= m:
            break
    return a


def alpha_G(E):
    return (E / EP) ** 2


def crossings():
    """Energies where 1/alpha_G meets 1/alpha_i (one-loop)."""
    out = {}
    for i, nm in enumerate(["α1", "α2", "α3"]):
        f = lambda L: inv_gauge(10 ** L)[i] - 1 / alpha_G(10 ** L)
        lo, hi = 15.0, 20.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if f(lo) * f(mid) <= 0: hi = mid
            else: lo = mid
        out[nm] = dict(log10_E_GeV=(lo + hi) / 2, inv_alpha=float(inv_gauge(10 ** ((lo + hi) / 2))[i]))
    return out


CONDITIONS = [
    ("Room temperature (300 K)", "T", 300.0),
    ("Centre of the Sun (1.57e7 K)", "T", 1.57e7),
    ("Quark-gluon plasma at the LHC (T = 300 MeV)", "Tgev", 0.300),
    ("QCD crossover (T = 156 MeV)", "Tgev", 0.156),
    ("Neutron-star core (quark chemical potential ~ 0.45 GeV)", "mu", 0.45),
    ("Electroweak epoch (T = 160 GeV)", "Tgev", 160.0),
    ("Planck temperature (1.417e32 K)", "T", 1.416784e32),
]


def table():
    rows = []
    for name, kind, v in CONDITIONS:
        T = v * KB_GEV if kind == "T" else v
        Q = 2 * math.pi * T if kind in ("T", "Tgev") else v
        r = dict(condition=name, scale_GeV=Q, alpha_G=alpha_G(Q))
        if Q >= 0.7:
            r["alpha_s"] = alpha_s(Q)
        if Q >= MZ:
            r["inv_alpha_i"] = inv_gauge(Q).tolist()
        rows.append(r)
    return rows


def figure(path, cross):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    L = np.linspace(math.log10(MZ), 19.6, 300)
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=110)
    for i, (c, nm) in enumerate(zip(["#257de0", "#f47230", "#00b894"], ["α₁ (hypercharge)", "α₂ (weak)", "α₃ (strong)"])):
        ax.plot(L, [inv_gauge(10 ** l)[i] for l in L], color=c, lw=2.4, label=nm)
    ax.plot(L, [min(1 / alpha_G(10 ** l), 200) for l in L], color="#6a4ce2", lw=2.4, ls="--", label="gravity, α_G = (E / E_Planck)²")
    for nm, c in cross.items():
        ax.plot(c["log10_E_GeV"], c["inv_alpha"], "o", color="k")
    ax.set_ylim(0, 70); ax.set_xlabel("log₁₀ energy or 2πT (GeV)"); ax.set_ylabel("1 / coupling")
    for x, lab in ((math.log10(2 * math.pi * 160), "electroweak\nepoch"), (math.log10(2 * math.pi * 1.416784e32 * KB_GEV), "Planck\ntemperature")):
        ax.axvline(x, color="#999", ls=":"); ax.text(x + 0.1, 62, lab, fontsize=10, color="#666")
    ax.set_title("Gravity joins the three forces near 10¹⁸–10¹⁹ GeV, one force at a time", fontsize=13)
    ax.legend(loc="center left"); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def run(out):
    os.makedirs(out, exist_ok=True)
    cross = crossings(); rows = table()
    figure(os.path.join(out, "c09_conditions.png"), cross)
    r = dict(crossings=cross, conditions=rows, E_Planck_GeV=EP)
    json.dump(r, open(os.path.join(out, "conditions.json"), "w"), indent=1, ensure_ascii=False)
    return r


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else "constants_conditions")
    print(json.dumps(r["crossings"], ensure_ascii=False))
    for x in r["conditions"]: print(x)
