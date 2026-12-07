"""Vector figures for the learning-onset paper.

Reads only docs/results/S1_onset.json (written by `nprime onset`), writes figs/*.pdf next to
this script. Run from the repository root:

    python docs/paper/onset/make_figs.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from nprime.onset import predict_onset  # noqa: E402

R = json.loads((ROOT / "docs" / "results" / "S1_onset.json").read_text())
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GREEN, RED, YELLOW, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#c9952a", "#8a8f98", "#222222"
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.fontsize": 7.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
GCOL = {"LPS prime graph X^(5,13)": YELLOW, "random 6-regular": BLUE,
        "small-world (ring, 10% rewired)": GREEN, "ring lattice": RED}
GLAB = {"LPS prime graph X^(5,13)": "LPS $X^{5,13}$", "random 6-regular": "random 6-regular",
        "small-world (ring, 10% rewired)": "small-world ($\\beta=0.1$)", "ring lattice": "ring lattice"}


def ints(d):
    return sorted(int(k) for k in d)


def fig_onset():
    o = R["O1"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    for name, r in o["rows"].items():
        Ls = ints(r["acc"])
        if Ls:
            m = [np.mean(r["acc"][str(L)]) for L in Ls]
            ax.plot(Ls, m, "o-", color=GCOL[name], ms=3, lw=1.2, label=f"{GLAB[name]} ($d_{{\\min}}={r['d_min']}$)")
            ax.axvline(r["d_min"], color=GCOL[name], lw=0.6, ls=":")
        Lr = ints(r["reach"])
        bx.plot(Lr, [r["reach"][str(L)] for L in Lr], "o-", color=GCOL[name], ms=2.5, lw=1.1, label=GLAB[name])
    ax.axhline(0.1, color=GREY, lw=0.6, ls="--")
    ax.set_xlabel("depth $L$")
    ax.set_ylabel("test accuracy (digits)")
    ax.set_title("(a) accuracy vs depth, 3 seeds")
    ax.legend(loc=(0.33, 0.3), fontsize=6.5)
    bx.set_xlabel("depth $L$")
    bx.set_ylabel("read-out neurons reached")
    bx.set_title("(b) light cone of the inputs")
    bx.text(12, 0.06, "ring: $d_{\\min}=343$", ha="right", color=RED, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "onset.pdf")


def fig_formula():
    rows = R["O3"]["rows"]
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    rr = [r for r in rows if r["graph"] == "random"]
    for k, c in zip(sorted({r["k"] for r in rr}), (RED, ORANGE, GREEN, BLUE)):
        rs = sorted([r for r in rr if r["k"] == k], key=lambda r: r["n"])
        ax.plot([r["n"] for r in rs], [r["d_min"] for r in rs], "o-", color=c, ms=4, lw=1, mfc="none", label=f"$k={k}$")
        ax.plot([r["n"] for r in rs], [predict_onset(r["n"], r["k"]) for r in rs], "x", color=c, ms=5)
    for r in rows:
        if r["graph"].startswith("LPS"):
            ax.plot(r["n"], r["d_min"], "*", color=YELLOW, ms=8)
            ax.plot(r["n"], predict_onset(r["n"], r["k"]), "x", color=INK, ms=4)
            p_, q_ = r["graph"].split("(")[1].rstrip(")").split(",")
            ax.annotate(f"$X^{{{p_},{q_}}}$",
                        (r["n"], r["d_min"]), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=YELLOW)
    ax.set_xscale("log")
    ax.set_xlabel("neurons $n$")
    ax.set_ylabel("onset depth")
    ax.set_title("measured $d_{\\min}$ (o, $\\star$) vs Eq. (2) ($\\times$)")
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "formula.pdf")


def fig_coverage():
    cases = R["O4"]["cases"]
    fig, axs = plt.subplots(1, 4, figsize=(6.8, 2.1), sharey=True)
    titles = ["ring, adjacent read-out", "2D torus, adjacent read-out", "random 6-reg., random read-out",
              "small-world, random read-out"]
    for ax, (name, rows), t in zip(axs, cases.items(), titles):
        L = [r["L"] for r in rows]
        ax.bar(L, [r["cover"] for r in rows], color="#e4e6ea", width=0.6, zorder=0, label="coverage $c(L)$")
        ax.plot(L, [r["probe"] for r in rows], "s--", color=GREEN, ms=3, lw=1, label="probe on covered inputs")
        ax.plot(L, [r["acc"] for r in rows], "o-", color=ORANGE, ms=3, lw=1.2, label="sparse network")
        ax.set_title(t, fontsize=7.5)
        ax.set_xlabel("depth $L$")
    axs[0].set_ylabel("accuracy / coverage")
    axs[0].set_ylim(0, 1.02)
    axs[0].legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "coverage.pdf")


def fig_tasks():
    o = R["O7"]["rows"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    cols = [BLUE, ORANGE, GREEN, YELLOW, INK]
    names = {"teacher": "linear teacher", "digits": "digits", "cancer": "breast cancer"}
    for c, (name, r) in zip(cols, [(k, v) for k, v in o.items() if not k.startswith("xor")]):
        Ls = ints(r["acc"])
        top = max(r["acc"].values())
        y = [(r["acc"][str(L)] - r["chance"]) / (top - r["chance"]) for L in Ls]
        lab = names.get(name, f"input {name[5:]} only")
        ax.plot([L - r["pred"] for L in Ls], y, "o-", color=c, ms=3, lw=1.1, label=f"{lab} ($L^*={r['pred']}$)")
    ax.axvline(0, color=GREY, ls=":", lw=0.7)
    ax.set_xlabel("$L - L^*_{\\mathrm{pred}}$")
    ax.set_ylabel("normalised accuracy")
    ax.set_title("(a) five tasks, onset at the predicted depth")
    ax.legend(fontsize=6.3, loc="upper left")
    o8 = R["O8"]
    for c, (name, r) in zip((RED, ORANGE), [(k, v) for k, v in o8.items() if k.startswith("xor")]):
        Ls = ints(r["acc"])
        a, b = name[3:].split("_")
        bx.plot(Ls, [r["acc_bias"][str(L)] for L in Ls], "o-", color=c, ms=3, lw=1.2, label=f"XOR$({a},{b})$, biases, $J={r['joint_cone']}$")
        bx.plot(Ls, [r["acc"][str(L)] for L in Ls], "x:", color=c, ms=3, lw=0.9, label=f"XOR$({a},{b})$, no biases")
        bx.axvline(r["joint_cone"], color=c, ls=":", lw=0.6)
    bx.axhline(o8["direct"]["bias"], color=GREEN, ls="-.", lw=0.8, label="direct wiring, biases")
    bx.set_ylim(0.4, 1.03)
    bx.set_xlabel("depth $L$")
    bx.set_ylabel("test accuracy")
    bx.set_title("(b) XOR of two inputs")
    bx.legend(fontsize=6, loc="center left")
    fig.tight_layout()
    fig.savefig(OUT / "tasks.pdf")


def fig_window():
    o = R["O5"]
    rows = list(o["rows"].values())
    depths = o["depths"]
    M = np.array([[r["acc"][str(L)] for L in depths] for r in rows])
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    im = ax.imshow(M, cmap="viridis", vmin=0.1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                    color="black" if M[i, j] > 0.6 else "white")
    ax.set_xticks(range(len(depths)))
    ax.set_xticklabels(depths)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['act']} $g={r['gain']:g}$, $\\chi_1={r['chi1']:.2f}$" for r in rows], fontsize=6.5)
    ax.set_xlabel("depth $L$ (onset at 3)")
    fig.colorbar(im, ax=ax, fraction=0.05, label="test accuracy")
    fig.tight_layout()
    fig.savefig(OUT / "window.pdf")


def fig_xor_delay():
    if "O9" not in R:
        return
    rows = R["O9"]["rows"]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for r in rows:
        for key, mk, col in (("L0", "o", RED), ("L1", "s", BLUE)):
            for s, acc in zip(r[key]["sens"], r[key]["acc"]):
                ax.scatter(max(s, 1e-12), acc, marker=mk, s=12, color=col, alpha=0.8, lw=0)
    ax.scatter([], [], marker="o", color=RED, label="depth $J$ (joint cone)")
    ax.scatter([], [], marker="s", color=BLUE, label="depth $J+1$")
    ax.set_xscale("log")
    ax.set_xlabel("init. sensitivity $\\max_r S_a S_b$")
    ax.set_ylabel("XOR test accuracy")
    ax.legend(fontsize=6.5, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "xor_delay.pdf")


if __name__ == "__main__":
    for f in (fig_onset, fig_formula, fig_coverage, fig_tasks, fig_window, fig_xor_delay):
        f()
        print(f.__name__)


def table_formula():
    rows = R["O3"]["rows"]
    lines = [r"\begin{tabular}{lrrccc}", r"\toprule",
             r"graph & $n$ & $k$ & Eq.~\eqref{eq:formula} & $\dmin$ & trained onset\\", r"\midrule"]
    for r in rows:
        g = "random" if r["graph"] == "random" else r["graph"].replace("LPS X^(", "LPS $X^{").replace(")", "}$")
        on = "--" if r["onset"] is None else str(r["onset"])
        lines.append(f"{g} & {r['n']:,} & {r['k']} & {predict_onset(r['n'], r['k'])} & {r['d_min']} & {on}\\\\".replace(",", "{,}", 1) if r["n"] >= 1000 else
                     f"{g} & {r['n']} & {r['k']} & {predict_onset(r['n'], r['k'])} & {r['d_min']} & {on}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT.parent / "table_formula.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    table_formula()


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def xor_delay_tex():
    if "O9" not in R:
        return
    rows = R["O9"]["rows"]
    st = {}
    S, Y = [], []
    for key in ("L0", "L1"):
        acc = np.array([a for r in rows for a in r[key]["acc"]])
        sen = np.array([s for r in rows for s in r[key]["sens"]])
        st[key] = (int((acc > 0.9).sum()), acc.size, float(np.median(sen)))
        S += list(np.log10(np.maximum(sen, 1e-14)))
        Y += list(acc > 0.9)
    S, Y = np.array(S), np.array(Y)
    auc = np.mean([(p > q) + 0.5 * (p == q) for p in S[Y] for q in S[~Y]])
    hi, lo = S > -4, S < -5
    ks = sorted({r["k"] for r in rows})
    txt = (
        f"To locate the cause we trained XOR on {len(rows)} input pairs of the same graph, chosen so that the number $k$ of read-out neurons "
        f"that see both inputs at depth $J$ ranges from {ks[0]} to {ks[-1]}, with all other inputs set to zero and three seeds per depth. "
        f"At depth $J$, {st['L0'][0]} of {st['L0'][1]} runs exceed 90\\% accuracy; at $J+1$, {st['L1'][0]} of {st['L1'][1]} do. "
        f"Success at $J$ is not explained by $k$: pairs with $k=1$ sometimes succeed and pairs with $k\\ge10$ sometimes fail. "
        f"It is explained, to a large extent, by the initial sensitivity $S_aS_b=\\max_{{r\\in R}}\\overline{{|\\Delta_a h_r|}}\\,\\overline{{|\\Delta_b h_r|}}$ "
        f"of the read-out to the two inputs (finite differences at initialisation): over all {len(S)} runs it separates successes from failures with "
        f"AUC {auc:.2f} (Figure~\\ref{{fig:xordelay}}); {int(Y[hi].sum())} of {int(hi.sum())} runs with $S_aS_b>10^{{-4}}$ succeed, against "
        f"{int(Y[lo].sum())} of {int(lo.sum())} with $S_aS_b<10^{{-5}}$. The median sensitivity rises from "
        f"{sci(st['L0'][2])} at $J$ to {sci(st['L1'][2])} at $J+1$. "
        "The mechanism is geometric. At depth $J$ the two signals reach the meeting neuron only along shortest paths, so each arrives as a "
        "product of $J$ random weights and $\\tanh'$ factors, which is often tiny; the gradient that builds the interaction is proportional to "
        "both. One layer later every walk that pauses once at a self-link also arrives (for a single shortest path there are $J+1$ such walks), "
        "and the signals add. The delay is therefore mainly an optimisation bottleneck, not a limit of expressivity: for pair $(0,10)$ with "
        "distractors present, 150 epochs at depth $J$ reach 95.8\\%, and with distractors removed 40 epochs reach 98.5\\%. "
        "It is not purely a matter of training time either: for pair $(0,1)$, where a single read-out neuron sees both inputs at $J$, "
        "neither change helps with the seed tested, and one read-out unit of the form $\\tanh(F(x_a)+G(x_b)+c)$ cannot represent XOR "
        "on its own (sum the margins of the four sign quadrants).\n"
    )
    (OUT.parent / "xor_delay.tex").write_text(txt)


if __name__ == "__main__":
    xor_delay_tex()
