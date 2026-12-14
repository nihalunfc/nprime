"""Figure 1 of the grand synthesis: registered predictions of the 14 Dec 2026 studies.

Counts are copied from each study's registered-verdict table (see the README).
Run: python docs/paper/grand-synthesis/make_fig.py OUTDIR
"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, passed, partly/undecided, failed)
ROWS = [
    ("Primes as a sieve society (PD)", 10, 0, 5),
    ("Black-hole instants (BH1)", 6, 1, 1),
    ("Big Bang as zero of the count (BB1)", 3, 2, 1),
    ("DEAD model, toy universes (DM)", 7, 2, 6),
    ("Markets, central vs local (MK1)", 6, 0, 10),
    ("Sleep and tissues (SE1)", 4, 0, 8),
    ("Origin of life (OL)", 2, 0, 4),
    ("Better clock (BC1)", 4, 0, 7),
    ("Felt duration (FT)", 0, 1, 4),
]
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
INK, MUTED, BASE = "#0b0b0b", "#5c5c5c", "#c2c2c2"

def main(out):
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    y = list(range(len(ROWS)))[::-1]
    for yi, (lab, p, q, f) in zip(y, ROWS):
        left = 0
        for val, col, txtcol in ((p, GOOD, "#ffffff"), (q, WARN, INK), (f, CRIT, "#ffffff")):
            if val:
                ax.barh(yi, val - 0.08, left=left + 0.04, height=0.62, color=col,
                        edgecolor="none")
                ax.text(left + val / 2, yi, str(val), ha="center", va="center",
                        color=txtcol, fontsize=8, fontweight="bold")
            left += val
        ax.text(left + 0.3, yi, f"{p}/{p+q+f}", va="center", color=MUTED, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in ROWS], color=INK)
    ax.set_xlabel("registered predictions (count)", color=MUTED)
    ax.set_xlim(0, 18.5)
    ax.set_xticks(range(0, 19, 2))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, color=BASE)
    ax.xaxis.grid(True, color="#e7e7e7", linewidth=0.6)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GOOD, label="passed"),
                       Patch(color=WARN, label="partly / strained / undecided"),
                       Patch(color=CRIT, label="failed")],
              loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig1_scorecard.{ext}"), dpi=200)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "figs")
