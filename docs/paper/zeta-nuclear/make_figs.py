"""Light, vector versions of the study Z1 figures for the paper: python make_figs.py ../../results/Z1_zeta_nuclear.json"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nprime import nuclear_figs as F

INK, MUTED, FAINT = "#1b1f2a", "#6b7080", "#d9dce3"


def _plt():
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    return plt


def _finish(fig, path, quality=None):
    fig.savefig(os.path.splitext(path)[0] + ".pdf")
    plt.close(fig)


F._plt, F._finish, F.INK, F.MUTED, F.FAINT = _plt, _finish, INK, MUTED, FAINT
F.CLS["Poisson"] = MUTED
F.YELLOW = "#b8860b"
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "../../results/Z1_zeta_nuclear.json"))
F.all_figures(R, "figs")
print(sorted(os.listdir("figs")))
