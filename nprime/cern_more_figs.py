"""Figures for study CM (twelve more CERN open-data tests). Reads docs/results/CM_cern_more.json.

  python -m nprime.cern_more_figs docs/results/CM_cern_more.json OUTDIR
writes cm01..cm08 as PNG (site) and PDF (paper).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#6b7280"


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    fig.savefig(out / f"{name}.pdf")


def figures(res: dict, out) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    names = []

    # cm01 entropy of hadronisation
    c = res["CM6"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    cols = {900: BLUE, 2360: GREEN, 7000: ORANGE}
    for E, col in cols.items():
        rr = [r for r in c["rows"] if r["sqrt_s_gev"] == E]
        ax[0].errorbar([r["ln_mean"] for r in rr], [r["S"] for r in rr], yerr=[r["S_err"] for r in rr], fmt="o", color=col, label=f"CMS pp {E/1000:g} TeV")
    x = np.linspace(1.1, 3.6, 50)
    ax[0].plot(x, [(math.exp(v) + 1) * math.log(math.exp(v) + 1) - math.exp(v) * v for v in x], color=GREY, ls="--", label="max entropy (geometric)")
    ax[0].plot(x, c["intercept"] + c["slope"] * x, color=RED, lw=1, label=f"fit slope {c['slope']:.3f}")
    ax[0].set_xlabel(r"$\ln\langle n\rangle$ (window $|\eta|<0.5\ldots2.4$)"); ax[0].set_ylabel("entropy S of P(n) [nats]"); ax[0].legend(fontsize=8)
    ax[0].set_title("Entropy of the hadron count")
    for R, col in [(0.2, BLUE), (0.4, GREEN), (0.6, ORANGE)]:
        jj = [j for j in c["jets"] if abs(j["R"] - R) < 1e-6]
        ax[1].errorbar([j["pt"] * R for j in jj], [j["S_bound"] for j in jj], yerr=[j["err"] / j["N"] for j in jj], fmt="o", ms=4, color=col, label=f"R={R}")
    xs = np.linspace(math.log(1), math.log(70), 60)
    q = c["jet_quad"]
    ax[1].plot(np.exp(xs), 1 + q[0] + q[1] * xs + q[2] * xs ** 2, color=RED, lw=1, label="quadratic in ln(pT R)")
    ax[1].set_xscale("log"); ax[1].set_xlabel(r"$p_T^{jet}\,R$ [GeV]"); ax[1].set_ylabel(r"entropy bound $\ln\langle N_{ch}\rangle+1$ [nats]")
    ax[1].set_title("Inside a jet (ALICE pp 13 TeV)"); ax[1].legend(fontsize=8)
    _save(fig, out, "cm01_entropy"); names.append("cm01_entropy"); plt.close(fig)

    # cm02 thermalisation
    c = res["CM7"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, (sysn, title) in enumerate([("pp13", "pp 13 TeV (ALICE)"), ("pbpb", "Pb-Pb 2.76 TeV (ALICE)")]):
        for sp, col in [("pi", BLUE), ("K", GREEN), ("p", ORANGE)]:
            rr = [r for r in c["fits"][sysn] if r["species"] == sp and 0 < r["q1"] < 0.5]
            ax[k].errorbar([r["dnde"] for r in rr], [r["q1"] for r in rr], yerr=[r["q1_err"] for r in rr], fmt="o", ms=4, color=col, label=sp)
        ax[k].set_xscale("log"); ax[k].set_yscale("log"); ax[k].set_xlabel(r"$dN_{ch}/d\eta$"); ax[k].set_ylabel("Tsallis q-1 (0 = thermal)")
        ax[k].set_title(title); ax[k].legend(fontsize=8)
    xx = np.geomspace(2, 30, 10)
    ax[0].plot(xx, 0.15 * (xx / 8) ** -1, color=GREY, ls="--", label="heat-bath prediction ~1/N")
    ax[0].legend(fontsize=8)
    _save(fig, out, "cm02_thermal"); names.append("cm02_thermal"); plt.close(fig)

    # cm03 HBT
    c = res["CM8"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].errorbar([p["dnde"] for p in c["pp"]], [p["R_geo"] for p in c["pp"]], yerr=[p["R_geo_err"] for p in c["pp"]], fmt="o", color=BLUE, label="ALICE pp 7 TeV")
    xx = np.geomspace(2.5, 30, 20)
    p0 = c["pp"][3]
    ax[0].plot(xx, p0["R_geo"] * (xx / p0["dnde"]) ** (1 / 3), color=GREY, ls="--", label="exponent 1/3")
    ax[0].plot(xx, p0["R_geo"] * (xx / p0["dnde"]) ** c["pp_exponent"], color=RED, lw=1, label=f"fit {c['pp_exponent']:.2f}")
    ax[0].set_xscale("log"); ax[0].set_xlabel(r"$dN_{ch}/d\eta$"); ax[0].set_ylabel(r"$(R_oR_sR_l)^{1/3}$ [fm] at $k_T\approx0.35$"); ax[0].legend(fontsize=8)
    ax[0].set_title("Size of the source in pp")
    AA = c["AA"]
    ax[1].errorbar([a["dnde13"] ** (1 / 0.33) for a in AA], [a["tau"] for a in AA], yerr=[a["err"] for a in AA], fmt="o", color=ORANGE)
    for a in AA:
        ax[1].annotate(a["exp"], (a["dnde13"] ** (1 / 0.33), a["tau"]), fontsize=6, xytext=(3, -8), textcoords="offset points")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel(r"central $dN_{ch}/d\eta$"); ax[1].set_ylabel(r"decoupling time $\tau_f$ [fm/c]")
    ax[1].set_title(f"Fireball lifetime, exponent {c['AA_exponent']:.3f}")
    _save(fig, out, "cm03_hbt"); names.append("cm03_hbt"); plt.close(fig)

    # cm04 NA49 onset
    c = res["CM10"]
    fig, ax = plt.subplots(figsize=(6, 4))
    pts = c["points"]
    ax.plot([p["F"] for p in pts], [p["AA"] for p in pts], "o", color=ORANGE, label="central A+A (NA49 compilation)")
    ax.plot([p["F"] for p in pts], [p["pp_per_Nw"] for p in pts], "s", color=BLUE, ms=4, label="p+p (same F, smoothed)")
    ax.axvline(c["F_kink"], color=RED, ls="--", lw=1, label=f"kink F={c['F_kink']:.2f}")
    ax.axvline(c["F_cross"], color=GREEN, ls=":", lw=1.5, label=f"A+A exceeds p+p F={c['F_cross']:.2f}")
    ax.set_xlabel(r"Fermi variable $F$ [GeV$^{1/2}$]"); ax.set_ylabel(r"$\langle\pi\rangle/\langle N_W\rangle$"); ax.legend(fontsize=8)
    ax.set_title("Onset of deconfinement: kink vs entropy excess")
    _save(fig, out, "cm04_onset"); names.append("cm04_onset"); plt.close(fig)

    # cm05 hierarchy ledger
    c = res["CM12"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for w, col in [(1.0, BLUE), (2.4, ORANGE)]:
        rr = [r for r in c["rows"] if r["whole_eta"] == w]
        ax.plot([r["sqrt_s_gev"] / 1000 for r in rr], [r["KL"] for r in rr], "o-", color=col, label=f"whole |eta|<{w} from {w/0.5:g} parts")
    ax.axhline(1, color=RED, ls="--", lw=1, label="one nat")
    ax.set_xscale("log"); ax.set_xlabel(r"$\sqrt{s}$ [TeV]"); ax.set_ylabel("KL(real || independent parts) [nats]"); ax.legend(fontsize=8)
    ax.set_title("Nats carried by the whole event")
    _save(fig, out, "cm05_ledger"); names.append("cm05_ledger"); plt.close(fig)

    # cm06 hadron spectrum r statistic
    c = res["CM13"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ref = c["ref"]
    labels = ["Poisson", "GOE", "GUE", "hadrons", "baryons", "mesons"]
    vals = [ref["poisson"], ref["goe"], ref["gue"], c["r"], c["baryons"]["r"], c["mesons"]["r"]]
    errs = [0, 0, 0, c["r_err"], c["baryons"]["err"], c["mesons"]["err"]]
    cols_ = [GREY, GREEN, BLUE, ORANGE, ORANGE, ORANGE]
    ax.bar(labels, vals, yerr=errs, color=cols_, capsize=3)
    ax.set_ylabel(r"$\langle r\rangle$ (spacing ratio)"); ax.set_ylim(0.3, 0.75)
    ax.set_title(f"PDG hadron spectrum, {c['n_ratios']} ratios in {c['n_sequences']} towers")
    _save(fig, out, "cm06_hadrons"); names.append("cm06_hadrons"); plt.close(fig)

    # cm07 Benford
    c = res["CM15"]["benford"]
    fig, ax = plt.subplots(figsize=(7, 4))
    d = np.arange(1, 10)
    ax.plot(d, np.log10(1 + 1 / d), "k--", label="Benford")
    for (k, v), col in zip(c.items(), [BLUE, GREEN, "#7c3aed", ORANGE, RED, GREY]):
        ax.plot(d, v["digits"], "o-", ms=3, color=col, label=f"{k} MAD {v['MAD']:.3f}")
    ax.set_xlabel("first digit"); ax.set_ylabel("fraction"); ax.legend(fontsize=7)
    ax.set_title("First digits of CMS dimuon kinematics (100k events)")
    _save(fig, out, "cm07_benford"); names.append("cm07_benford"); plt.close(fig)

    # cm08 Higgs
    c = res["CM17"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(c["masses"], bins=np.arange(110, 151, 2), color=BLUE, alpha=0.8)
    ax[0].axvline(c["mu"], color=GREEN, label=f"fit {c['mu']:.1f} GeV"); ax[0].axvline(129, color=RED, ls="--", label="two-loop estimate 129")
    ax[0].set_xlabel(r"$m_{4\ell}$ [GeV]"); ax[0].set_ylabel("events / 2 GeV"); ax[0].legend(fontsize=8)
    ax[0].set_title("CMS 2011-12 four-lepton candidates")
    pr = np.array(c["profile"])
    ax[1].plot(pr[:, 0], pr[:, 1], color=BLUE); ax[1].axhline(1, color=GREY, ls=":"); ax[1].axhline(4, color=GREY, ls=":")
    ax[1].axvline(129, color=RED, ls="--")
    ax[1].set_xlabel(r"$m_H$ [GeV]"); ax[1].set_ylabel(r"$-2\Delta\ln L$"); ax[1].set_ylim(0, 15)
    ax[1].set_title(f"129 GeV sits at {c['z_129']:.1f} sigma")
    _save(fig, out, "cm08_higgs"); names.append("cm08_higgs"); plt.close(fig)
    return names


if __name__ == "__main__":  # pragma: no cover
    res = json.loads(Path(sys.argv[1]).read_text())
    print(figures(res, sys.argv[2] if len(sys.argv) > 2 else "cern_more_figs"))
