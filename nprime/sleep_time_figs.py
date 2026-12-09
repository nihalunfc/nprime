"""Figures and summary for study G5 (sleep emergence and the brain's time count)."""
import json
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a", "#8e6bd8"
SCOL = {"wake": BLUE, "nrem": ORANGE, "rem": GREEN, "iso": PURPLE}
SNAME = {"wake": "awake", "nrem": "NREM sleep", "rem": "REM sleep", "iso": "isoflurane"}
DSNAME = {"000061": "rats (DANDI:000061)", "001695": "mice (DANDI:001695)", "000458": "mice, isoflurane (DANDI:000458)"}


def build(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    with open(results) as f:
        res = json.load(f)
    rows = [r for r in res["sessions"] if r.get("time")]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # ---- fig 1: time count by state
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5))
    for k, ds in enumerate(("000061", "001695", "000458")):
        order = ("wake", "iso") if ds == "000458" else ("wake", "nrem", "rem")
        for r in [r for r in rows if r["dataset"] == ds]:
            xs = [i for i, s in enumerate(order) if s in r["time"]]
            ys = [r["time"][order[i]]["lnNT"] for i in xs]
            ax[k].plot(xs, ys, "-", color=GREY, lw=0.6, alpha=0.7)
            for i, y in zip(xs, ys):
                ax[k].plot(i, y, "o", ms=3, color=SCOL[order[i]])
        ax[k].set_xticks(range(len(order)), [SNAME[s] for s in order])
        ax[k].set_xlim(-0.4, len(order) - 0.6)
        ax[k].set_title(DSNAME[ds], loc="left", fontsize=9)
    ax[0].set_ylabel("ln N_T (nats): instants told apart per minute")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"g5_timecount.{ext}"), dpi=200)
    plt.close(fig)

    # ---- fig 2: time count vs entropy, and vs order
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5))
    for r in rows:
        for s, v in r["time"].items():
            ax[0].scatter(v["sigma"], v["lnNT"], s=10, color=SCOL[s], alpha=0.8)
            ax[1].scatter(v["H"], v["lnNT"], s=10, color=SCOL[s], alpha=0.8)
    ax[0].set_xlabel("entropy production σ (nats per 50 ms bin)")
    ax[0].set_ylabel("ln N_T (nats)")
    ax[0].set_title("a  time count vs irreversibility", loc="left")
    ax[1].set_xlabel("state entropy H of the population total (nats)")
    ax[1].set_title("b  time count vs state entropy", loc="left")
    for s in ("wake", "nrem", "rem", "iso"):
        ax[0].scatter([], [], color=SCOL[s], label=SNAME[s])
    ax[0].legend(frameon=False, fontsize=7.5)
    for r in res["sessions"]:
        if not r.get("time"):
            continue
        if r["dataset"] == "000458" and "C_brain" in r:
            dc = r["C_brain"]["iso"] - r["C_brain"]["wake"]
            dn = r["time"]["iso"]["lnNT"] - r["time"]["wake"]["lnNT"]
            ax[2].scatter(dc, dn, s=14, color=SCOL["iso"])
        elif "states" in r and "wake" in r["states"] and "nrem" in r["states"]:
            dc = r["states"]["nrem"]["C_brain_net"] - r["states"]["wake"]["C_brain_net"]
            dn = r["time"]["nrem"]["lnNT"] - r["time"]["wake"]["lnNT"]
            ax[2].scatter(dc, dn, s=14, color=SCOL["nrem"])
    ax[2].axhline(0, color=GREY, lw=0.8)
    ax[2].axvline(0, color=GREY, lw=0.8)
    ax[2].set_xlabel("change in brain-level order C (nats)")
    ax[2].set_ylabel("change in ln N_T (nats)")
    ax[2].set_title("c  more order, less time", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"g5_entropy_order.{ext}"), dpi=200)
    plt.close(fig)

    # ---- fig 3: sleep emergence
    em = [r for r in res["sessions"] if "states" in r and "wake" in r["states"] and "nrem" in r["states"]]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for r in em:
        c = BLUE if r["dataset"] == "001695" else ORANGE
        ax[0].plot([0, 1], [r["states"]["wake"]["C_brain_net"], r["states"]["nrem"]["C_brain_net"]], "-o", ms=3,
                   lw=0.7, color=c)
    ax[0].plot([], [], color=ORANGE, label="rats: amygdala, piriform, hippocampus")
    ax[0].plot([], [], color=BLUE, label="mice: CA1, CA3, retrosplenial")
    ax[0].legend(frameon=False, fontsize=7.5)
    ax[0].set_xticks([0, 1], ["awake", "NREM sleep"])
    ax[0].set_ylabel("brain-level collective information (nats)")
    ax[0].set_title("a  far below one nat in both states", loc="left")
    Y, t = [], None
    for r in em:
        for it in r["transitions"]["items"]:
            tt = np.array(it["t"])
            y = np.array(it["lnR"])
            Y.append(y - np.nanmean(y[tt < 0]))
            t = tt
    Y = np.array(Y)
    m, se = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(np.sum(np.isfinite(Y), 0))
    ax[1].fill_between(t, m - 2 * se, m + 2 * se, color=ORANGE, alpha=0.25, lw=0)
    ax[1].plot(t, m, color=ORANGE)
    ax[1].axvline(0, color="k", ls=":", lw=1)
    ax[1].set_xlabel("time from scored sleep onset (s)")
    ax[1].set_ylabel("ln R - pre-onset level")
    ax[1].set_title(f"b  mean of {len(Y)} wake → NREM transitions (±2 SE)", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"g5_sleep.{ext}"), dpi=200)
    plt.close(fig)

    summ = []
    for r in res["sessions"]:
        if not r.get("time"):
            continue
        d = dict(session=r["session"], dataset=r["dataset"],
                 lnNT={k: v["lnNT"] for k, v in r["time"].items()},
                 sigma={k: v["sigma"] for k, v in r["time"].items()},
                 H={k: v["H"] for k, v in r["time"].items()},
                 rate={k: v["rate"] for k, v in r["time"].items()})
        if "states" in r:
            d["C_brain"] = {k: v["C_brain_net"] for k, v in r["states"].items()}
        elif "C_brain" in r:
            d["C_brain"] = r["C_brain"]
        summ.append(d)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(dict(verdicts=res["verdicts"], sessions=summ), f, indent=1, default=float)
    return summ
