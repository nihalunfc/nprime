"""Figures and summary numbers for study G4 (brain-wide onset under anaesthesia)."""
import json
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a"
CORTEX = ("MO", "SS", "VIS", "ACA", "ORB", "RSP", "PL", "ILA", "AUD", "TEa", "AI", "FRP", "GU")
HIPPO = ("CA", "DG", "SUB", "ProS", "POST", "PRE")


def region_class(a):
    if a.startswith(CORTEX):
        return "cortex"
    if a.startswith(HIPPO):
        return "hippocampus"
    return "thalamus / other"


CLASS_COL = {"cortex": BLUE, "thalamus / other": ORANGE, "hippocampus": GREEN}


def summary(res):
    rows = [r for r in res["sessions"] if "states" in r]
    out = []
    for r in rows:
        a, n = r["states"]["awake_50ms"], r["states"]["anaes_50ms"]
        tc = r["time_course"]["20s"]
        f = tc["fit"] or {}
        out.append(dict(session=r["session"], areas=len(r["areas"]), units=int(sum(r["n_units"])),
                        C_awake=a["C_brain_net"], C_anaes=n["C_brain_net"],
                        Cg_awake=a["C2_gauss_meas"], Cg_anaes=n["C2_gauss_meas"],
                        g2_awake=a["g2"], g2_anaes=n["g2"], subg_awake=a["subg_median"],
                        BC_awake=a["bimodality"]["bc"], BC_anaes=n["bimodality"]["bc"],
                        dip_p_anaes=n["bimodality"]["dip_p"],
                        t0_after_induction=f.get("t0", np.nan) - r["induction"][0],
                        induction_len=r["induction"][1] - r["induction"][0],
                        rise=f.get("rise_10_90"), dBIC=f.get("dBIC"), b=f.get("b"), awake_sd=tc["awake_sd"],
                        C_thin_awake=r["controls"]["rate_matched"]["awake"]["mean"],
                        C_thin_anaes=r["controls"]["rate_matched"]["anaes"]["mean"],
                        C_sub_awake=r["controls"]["unit_matched"]["awake"]["mean"],
                        C_sub_anaes=r["controls"]["unit_matched"]["anaes"]["mean"],
                        C_still=r["controls"]["awake_running"]["still"]["C_brain"],
                        C_running=r["controls"]["awake_running"]["running"]["C_brain"]))
    return out


def build(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    with open(results) as f:
        res = json.load(f)
    rows = [r for r in res["sessions"] if "states" in r]
    S = summary(res)
    v = res["verdicts"]
    abrupt = set(v["P4"]["abrupt"])
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # ---- fig 1: states
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for s in S:
        ax[0].plot([0, 1], [s["C_awake"], s["C_anaes"]], "-", color=GREY, lw=0.8)
        ax[0].plot([0, 1], [s["C_awake"], s["C_anaes"]], "o", color=BLUE, ms=3.5)
    ax[0].axhline(1, ls="--", color=RED, lw=1)
    ax[0].text(-0.08, 1.02, "one nat", color=RED, ha="left", va="bottom", fontsize=8)
    ax[0].set_xticks([0, 1], ["awake", "isoflurane"])
    ax[0].set_ylabel("brain-level collective information (nats)")
    ax[0].set_title("a  brain over shuffled areas", loc="left")
    ax[1].scatter([s["g2_awake"] for s in S], [s["g2_anaes"] for s in S], color=BLUE, s=14)
    ax[1].plot([0, 1.05], [0, 1.05], color=GREY, lw=0.8)
    ax[1].axhline(1, ls="--", color=RED, lw=1)
    ax[1].axvline(1, ls="--", color=RED, lw=1)
    ax[1].set_xlim(0, 1.05)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_xlabel("g$_2$ awake")
    ax[1].set_ylabel("g$_2$ isoflurane")
    ax[1].set_title("b  renormalised inter-area coupling", loc="left")
    ax[2].scatter([s["BC_awake"] for s in S], [s["BC_anaes"] for s in S], color=BLUE, s=14)
    ax[2].axhline(5 / 9, ls="--", color=RED, lw=1)
    ax[2].axvline(5 / 9, ls="--", color=RED, lw=1)
    ax[2].plot([0, 1], [0, 1], color=GREY, lw=0.8)
    ax[2].set_xlim(0.15, 0.95)
    ax[2].set_ylim(0.15, 0.95)
    ax[2].set_xlabel("bimodality coefficient, awake")
    ax[2].set_ylabel("bimodality coefficient, isoflurane")
    ax[2].set_title("c  is the brain total two-state?", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"g4_states.{ext}"), dpi=200)
    plt.close(fig)

    # ---- fig 2: induction time courses
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for r in rows:
        tc = r["time_course"]["20s"]
        t = np.array(tc["t"]) - r["induction"][0]
        y = np.array(tc["lnR"])
        a0 = np.nanmean(y[t < 0]) if (t < 0).any() else y[0]
        col = ORANGE if r["session"] in abrupt else GREY
        ax[0].plot(t, y - a0, color=col, lw=1 if col == ORANGE else 0.7, alpha=0.9)
    ax[0].axvspan(0, np.median([s["induction_len"] for s in S]), color=GREEN, alpha=0.12)
    ax[0].text(5, ax[0].get_ylim()[1] * 0.92, "induction (5% isoflurane)", color=GREEN, fontsize=8)
    ax[0].set_xlabel("time from start of induction (s)")
    ax[0].set_ylabel("ln R(t) - pre-induction level")
    ax[0].set_title("a  brain variance ratio through induction (orange: abrupt by the pre-registered rule)",
                    loc="left", fontsize=8.5)
    # example: session with most areas among abrupt ones
    ex = max([r for r in rows if r["session"] in abrupt] or rows, key=lambda r: len(r["areas"]))
    tc = ex["time_course"]["20s"]
    t = np.array(tc["t"]) - ex["induction"][0]
    yb = np.array(tc["lnR_area"])
    for j, a in enumerate(ex["areas"]):
        ax[1].plot(t, yb[:, j] - np.nanmean(yb[t < 0, j]), color=CLASS_COL[region_class(a)], lw=0.8, alpha=0.8)
    y = np.array(tc["lnR"])
    ax[1].plot(t, y - np.nanmean(y[t < 0]), color="k", lw=1.8, label="brain")
    f = tc["fit"]
    ax[1].axvline(f["t0"] - ex["induction"][0], color="k", ls=":", lw=1)
    for c, col in CLASS_COL.items():
        ax[1].plot([], [], color=col, label=c)
    ax[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    ax[1].set_xlabel("time from start of induction (s)")
    ax[1].set_ylabel("ln R - pre-induction level")
    ax[1].set_title(f"b  one session ({ex['session'].split('_')[0]}): brain vs each area", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"g4_induction.{ext}"), dpi=200)
    plt.close(fig)

    # ---- fig 3: area onsets relative to brain onset
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ylab = []
    for k, r in enumerate([r for r in rows if r["session"] in abrupt]):
        tc = r["time_course"]["20s"]
        t0 = tc["fit"]["t0"]
        for fa in tc["area_fits"]:
            if "t0" not in fa or abs(fa["b"]) <= 3 * tc["awake_sd"]:
                continue
            d = fa["t0"] - t0
            ax.plot(np.clip(d, -400, 400), k, "o", ms=5, color=CLASS_COL[region_class(fa["area"])],
                    mfc="none" if fa["b"] < 0 else CLASS_COL[region_class(fa["area"])])
        ylab.append(r["session"].split("_")[0])
    ax.axvspan(-60, 60, color=GREY, alpha=0.15)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(ylab)), ylab)
    ax.set_xlabel("area onset minus brain onset (s); open = area order falls")
    ax.set_title("Brain-wide? Area onsets in sessions with an abrupt brain onset (grey: ±60 s)", loc="left", fontsize=9)
    for c, col in CLASS_COL.items():
        ax.plot([], [], "o", color=col, label=c)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"g4_areas.{ext}"), dpi=200)
    plt.close(fig)

    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(dict(verdicts=v, sessions=S), f, indent=1, default=float)
    return S
