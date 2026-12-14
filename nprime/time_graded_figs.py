"""Study TG figures: python -m nprime.time_graded_figs RESULT.json OUTDIR"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"D30": "#338ced", "steady": "#e76624", "fast": "#00a888"}
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"


def main(res, out):
    R = json.load(open(res))
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
    # (a) sleep depth: medians across stages
    m = R["state_medians"]["hmc"]
    order = ["W", "N1", "N2", "N3"]
    a = ax[0]
    for k, lab, mk in (("lnNT", "time count ln N_T", "o"), ("D30", "slow drift D30", "s")):
        v = [m[s][k] for s in order]
        a.plot(order, v, marker=mk, lw=2, ms=8, color=INK if k == "lnNT" else C["D30"], label=lab)
    v = [m[s]["steady"] * 10 for s in order]
    a.plot(order, v, marker="^", lw=2, ms=8, color=C["steady"], label="steady irreversibility ×10")
    a.set_title("(a) Sleep depth, 151 nights: medians per stage", loc="left", fontsize=10)
    a.set_xlabel("deeper sleep →")
    a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=8.5)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    # (b) coefficients with 95% intervals
    b = ax[1]
    rows = []
    for ds, nm in (("hmc", "Sleep (151)"), ("pig", "Pigs (11)")):
        d = R["datasets"][ds]
        rows += [(nm, "drift D30", d["b_D30"], d["ci_D30"], C["D30"]),
                 (nm, "steady, 0.5 s", d["b_steady"], d["ci_steady"], C["steady"]),
                 (nm, "fast, 64 Hz", d["b_fast"], d["ci_fast"], C["fast"])]
    ys = [0, 1, 2, 3.6, 4.6, 5.6]
    for y, (nm, lab, bb, ci, col) in zip(ys, rows):
        b.plot(ci, [y, y], color=col, lw=2.5, solid_capstyle="round")
        b.plot([bb], [y], "o", color=col, ms=8, mec="white", mew=2)
        b.text(-0.62, y, lab, va="center", ha="left", fontsize=8.5, color=INK)
    b.axvline(0, color=MUTED, lw=1)
    b.axvline(0.10, color="#eb6263", lw=1.2, ls="--")
    b.text(0.11, 6.15, "registered bar +0.10", color="#eb6263", fontsize=8)
    b.text(0.72, 1, "Sleep\n151 nights", ha="right", va="center", fontsize=9, color=MUTED)
    b.text(0.72, 4.6, "Pigs\n11 animals", ha="right", va="center", fontsize=9, color=MUTED)
    b.set_xlim(-0.65, 0.75); b.set_ylim(6.5, -0.6); b.set_yticks([])
    b.set_xlabel("coefficient on ln N_T (within-subject ranks), 95% interval")
    b.set_title("(b) What moves with the count", loc="left", fontsize=10)
    for s in ("top", "right", "left"):
        b.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"tg_main.{ext}"), dpi=200)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
