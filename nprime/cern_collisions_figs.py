"""Figures for study CE1 (CERN collisions). Palette: N Prime validated categorical order
(blue, orange, green, violet), red reserved for failures, grey for theory/guides."""
from __future__ import annotations

import os

import numpy as np

BLUE, ORANGE, GREEN, VIOLET, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#8b5cf6", "#eb6263", "#8a8f98", "#222222"


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9aa0a6", "axes.labelcolor": INK, "xtick.color": "#555",
                         "ytick.color": "#555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "legend.frameon": False, "lines.linewidth": 2})


def _mark(fig, ax):
    fig.text(0.995, 0.005, "N Prime · nihalsulaiman.com", ha="right", va="bottom", fontsize=6, color="#bbbbbb")


def figures(R, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .cern_collisions import flow_tc
    _style(plt)
    os.makedirs(outdir, exist_ok=True)
    made = []

    def save(fig, name):
        fig.tight_layout()
        _mark(fig, None)
        for ext in ("png",):
            fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=160)
        plt.close(fig)
        made.append(name)

    # 1 onset: collective information vs multiplicity
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    cols = {"pp 13 TeV": BLUE, "p-Pb 5.02 TeV": ORANGE, "Xe-Xe 5.44 TeV": GREEN, "Pb-Pb 5.02 TeV": VIOLET}
    for name, s in R["E_small_systems"]["systems"].items():
        N = [c["Nch"] for c in s["classes"]]; Cn = [max(c["C_nats"], 1e-4) for c in s["classes"]]
        ax.plot(N, Cn, color=cols[name], label=f"{name} (ALICE v2, v3 → theory)")
    if R.get("E_flow_classes"):
        cl = R["E_flow_classes"]
        N = np.array([c["N_mean"] for c in cl]); Cd = np.array([c["C_DV"] for c in cl]); e = np.array([c["C_DV_err"] for c in cl])
        ok = Cd - e > 1e-3
        ax.errorbar(N[ok], Cd[ok], yerr=e[ok], fmt="o", ms=6, color=INK, mfc="white", mew=1.6, capsize=2,
                    label="Pb-Pb 5.02 TeV open data: certified lower bound")
        ax.scatter(N[~ok], np.full((~ok).sum(), 1.2e-3), marker="v", color=INK, s=22, label="bound not above zero")
    ax.axhline(1.0, color=RED, lw=1.2, ls="--"); ax.text(1.05 * 4, 1.12, "one nat", color=RED, fontsize=9)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-3, 60); ax.set_xlim(4, 4000)
    ax.set_xlabel("charged particles per event in the ALICE barrel (|η| < 0.8)")
    ax.set_ylabel("collective information C (nats)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "ce_onset")

    # 2 v2 and c2{4} from own data
    if R.get("E_flow_classes"):
        cl = R["E_flow_classes"]
        N = np.array([c["N_mean"] for c in cl])
        fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6))
        v2 = [c["v2_gap"] or np.nan for c in cl]; v3 = [c["v3_gap"] or np.nan for c in cl]
        axs[0].plot(N, v2, "o-", color=BLUE, ms=5, label="v2{2, |Δη| > 0.8}")
        axs[0].plot(N, v3, "s-", color=ORANGE, ms=5, label="v3{2, |Δη| > 0.8}")
        axs[0].set_xscale("log"); axs[0].set_xlabel("selected tracks per event"); axs[0].set_ylabel("flow coefficient"); axs[0].legend(fontsize=8)
        c4 = np.array([c["c24"] for c in cl]); e4 = np.array([c["c24_err"] for c in cl])
        axs[1].errorbar(N, c4 * 1e5, yerr=e4 * 1e5, fmt="o", color=GREEN, ms=5, capsize=2)
        axs[1].axhline(0, color=GREY, lw=1)
        axs[1].set_xscale("log"); axs[1].set_xlabel("selected tracks per event"); axs[1].set_ylabel("c2{4} × 10⁵ (negative = collective)")
        save(fig, "ce_flow")

    # 3 strangeness information
    st = R["E_strangeness_pp"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(st["dNdeta"], np.maximum(st["D_nats"], 1e-4), "o-", color=ORANGE, ms=5, label="pp 7 TeV, ALICE yields (π, K, p, Λ, Ξ, Ω)")
    if R.get("E4_strange_own"):
        so = [r for r in R["E4_strange_own"] if "D_nats_detector" in r]
        ax.plot([r["N_mean"] / 1.38 for r in so], [max(r["D_nats_detector"], 1e-4) for r in so], "s", color=VIOLET, ms=5,
                label="Pb-Pb open data, K0S + Λ per track (detector level)")
    if st.get("dNdeta_cross_1nat_extrapolated"):
        ax.axvline(st["dNdeta_cross_1nat_extrapolated"], color=GREY, ls=":", lw=1.2)
        ax.text(st["dNdeta_cross_1nat_extrapolated"] * 1.05, 2e-4, "extrapolated\none-nat point", fontsize=8, color="#555")
    ax.axhline(1, color=RED, ls="--", lw=1.2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("dN_ch/dη"); ax.set_ylabel("composition information per event (nats)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "ce_strangeness")

    # 4 time count of a collision
    t1 = R["T1_time_count"]
    S = np.array([r["S_per_unit_eta"] for r in t1["rows"]]); Np = np.array([r["N_planck"] for r in t1["rows"]])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(S, Np, "o", color=BLUE, ms=6, label=f"Pb-Pb 2.76 TeV, HBT lifetimes (slope {t1['beta']:.2f})")
    for lab, b in (("records law (slope 1)", 1.0), ("counter law (slope 1/2)", 0.5)):
        ax.plot(S, Np[0] * (S / S[0]) ** b, color=GREY, ls="--" if b == 1 else ":", lw=1.2)
        ax.text(S[-1] * 0.95, Np[0] * (S[-1] / S[0]) ** b, lab, fontsize=8, color="#555", ha="right", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("entropy per unit rapidity, S")
    ax.set_ylabel("Planckian instants per collision")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "ce_timecount")

    # 5 entropy vs energy
    t2 = R["T2_entropy_energy"]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    x = np.array([p["sqrt_sNN_GeV"] for p in t2["points"]]); y = np.array([p["dNdeta_per_pair"] for p in t2["points"]])
    e = np.array([p["err"] for p in t2["points"]])
    ax.errorbar(x, y, yerr=e, fmt="o", color=GREEN, ms=6, capsize=2, label="central A-A (PHOBOS, ALICE)")
    xx = np.logspace(1.6, 3.8, 50)
    ax.plot(xx, y[-1] * (xx / x[-1]) ** (2 * t2["alpha"]), color=GREY, lw=1.2, label=f"s^{t2['alpha']:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("√s_NN (GeV)"); ax.set_ylabel("(2/N_part) dN_ch/dη")
    ax.legend(fontsize=8)
    save(fig, "ce_entropy")

    # 6 CP arrow in nats
    t3 = R["T3_cp_arrow"]
    items = [("kaon T violation\n(CPLEAR)", t3["kaon"]["nats_per_event"], BLUE),
             ("B⁰ T violation, tagged\n(BaBar, Q = 0.33)", t3["B0"]["nats_per_pair_with_tagging"], ORANGE),
             ("B⁰ T violation,\nperfect tag", t3["B0"]["nats_per_tagged_pair_perfect"], ORANGE)]
    lh = R.get("T3_lhcb", {})
    if "A_CP" in lh:
        items.append(("B± → K±K⁺K⁻ CP\n(own LHCb, global)", lh["nats_per_decay_global"], GREEN))
        if lh["dalitz_kl_excess"] > 0:
            items.append(("B± → K±K⁺K⁻ CP\n(own, Dalitz excess)", lh["dalitz_kl_excess"], GREEN))
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.bar(range(len(items)), [i[1] for i in items], color=[i[2] for i in items], width=0.6)
    ax.axhline(3.285, color=RED, ls="--", lw=1.2); ax.text(len(items) - 0.6, 3.6, "arrow decided (3.285 nats)", color=RED, fontsize=8, ha="right")
    ax.set_yscale("log"); ax.set_xticks(range(len(items))); ax.set_xticklabels([i[0] for i in items], fontsize=7.5)
    ax.set_ylabel("arrow information per event (nats)")
    save(fig, "ce_cp_arrow")

    # 7 clocks
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.5))
    p4 = R["T4_pdg"]
    axs[0].bar(np.arange(len(p4["hist_log10_ticks"])), p4["hist_log10_ticks"], color=VIOLET, width=0.8)
    axs[0].set_xlabel("log10 (m/Γ) = log10 internal ticks per lifetime"); axs[0].set_ylabel("PDG particles")
    if R.get("T4_decay_data"):
        for name, col in (("K0S", BLUE), ("Lambda", ORANGE)):
            d = R["T4_decay_data"][name]
            ct = np.array(d["hist_ct"]); y = np.array(d["hist_y"]); ey = np.array(d["hist_err"])
            ok = y > 0
            axs[1].errorbar(ct[ok], y[ok], yerr=ey[ok], fmt="o", ms=3, color=col, label=f"{name}: cτ = {d['ctau_cm']:.2f} cm (PDG {d['pdg_ctau_cm']})")
        axs[1].set_yscale("log"); axs[1].set_xlabel("proper decay length cτ (cm)"); axs[1].set_ylabel("signal candidates"); axs[1].legend(fontsize=7)
    en = R["T4_ensemble"]
    Ns = [p["N"] for p in en["points"]]; NT = [p["N_T"] for p in en["points"]]
    axs[2].plot(Ns, NT, "o-", color=GREEN, ms=5, label=f"N decaying particles (slope {en['beta']:.2f})")
    axs[2].axhline(R["theory"]["bit_clock"]["N_T"], color=GREY, ls=":", lw=1.2)
    axs[2].text(12, R["theory"]["bit_clock"]["N_T"] * 1.1, "one particle: 1.197", fontsize=8, color="#555")
    axs[2].set_xscale("log"); axs[2].set_yscale("log"); axs[2].set_xlabel("particles read together"); axs[2].set_ylabel("instants N_T"); axs[2].legend(fontsize=7)
    save(fig, "ce_clocks")

    # 8 number patterns
    if R.get("T5_patterns"):
        ts = R["T5_patterns"]["tests"]
        fig, ax = plt.subplots(figsize=(7.6, 3.4))
        labels = [f"{t['sample']}\n{t['test'].replace('residues ', '')}" for t in ts]
        p = np.array([max(t["p"], 1e-12) for t in ts])
        ax.bar(range(len(ts)), -np.log10(p), color=[BLUE if t["sample"] == "ntrk" else ORANGE for t in ts], width=0.7)
        ax.axhline(-np.log10(0.01 / len(ts)), color=RED, ls="--", lw=1.2)
        ax.text(len(ts) - 0.5, -np.log10(0.01 / len(ts)) + 0.1, "significance bar (Bonferroni)", fontsize=8, color=RED, ha="right")
        ax.set_xticks(range(len(ts))); ax.set_xticklabels(labels, fontsize=5.5, rotation=90)
        ax.set_ylabel("−log10 p"); ax.set_title("blue: selected tracks · orange: SPD tracklets", fontsize=8, color="#555")
        save(fig, "ce_patterns")
    return made
