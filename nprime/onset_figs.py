"""Figures for the learning-onset study (``nprime onset``).  Same palette and watermark as the gallery."""
from __future__ import annotations

import os

import numpy as np

from .onset import predict_onset
from .explained import _plt, _finish, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED

YELLOW = "#e5b53b"
GCOL = {"LPS prime graph X^(5,13)": YELLOW, "random 6-regular": BLUE,
        "small-world (ring, 10% rewired)": AQUA, "ring lattice": RED}
SHORT = {"LPS prime graph X^(5,13)": "prime graph LPS X^(5,13)", "random 6-regular": "random 6-regular",
         "small-world (ring, 10% rewired)": "small-world (10% rewired)", "ring lattice": "ring lattice (local)"}


def _ints(d):
    return sorted(int(k) for k in d)


def f1_replicate(res, path):
    o = res["O1"]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12.5, 6.8), dpi=110)
    for name, r in o["rows"].items():
        Ls = _ints(r["acc"])
        if not Ls:
            ax.plot([], [], color=GCOL[name], lw=2.4,
                    label=f"{SHORT[name]}: first contact at {r['d_min']} layers (chance at every depth shown)")
            continue
        m = np.array([np.mean(r["acc"][str(L)]) for L in Ls])
        lo = np.array([np.min(r["acc"][str(L)]) for L in Ls])
        hi = np.array([np.max(r["acc"][str(L)]) for L in Ls])
        ax.fill_between(Ls, lo, hi, color=GCOL[name], alpha=0.18, lw=0)
        ax.plot(Ls, m, "o-", color=GCOL[name], lw=2.4, ms=6,
                label=f"{SHORT[name]}: first contact at {r['d_min']} layers")
        ax.axvline(r["d_min"], color=GCOL[name], lw=1.2, ls=":", alpha=0.9)
    ax.axhline(0.1, color=MUTED, lw=1, ls="--")
    ax.text(10.4, 0.12, "chance (1 in 10)", color=MUTED, ha="right")
    ax.set_xlim(0.6, 10.5)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("number of sparse layers")
    ax.set_ylabel("test accuracy (handwritten digits)")
    ax.set_title("Blind until the depth reaches the read-out, then learning in one layer")
    ax.legend(loc="center right", fontsize=11)
    fig.text(0.01, 0.01, f"{o['nodes']:,} neurons, 6 links each + self-link, tanh; read-out = the 64 neurons farthest from the 64 input pixels.\n"
             "Dotted lines: graph distance computed before training. Shaded band = 3 seeds.", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _finish(fig, path)


def f2_placement(res, path):
    o = res["O1"]["placement"]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12.5, 6.2), dpi=110)
    names = list(o)
    y = np.arange(len(names))[::-1]
    for yi, nm in zip(y, names):
        r = o[nm]
        Ls = _ints(r["acc"])
        a_before, a_at = r["acc"][str(Ls[0])], r["acc"][str(Ls[-1])]
        col = YELLOW if nm.startswith("LPS") else BLUE
        ax.barh(yi, a_at, color=col, alpha=0.9, height=0.55)
        ax.text(a_at + 0.01, yi, f"{a_at:.0%} at {Ls[-1]} layers  (chance at {Ls[0]})", va="center", color=INK, fontsize=12)
    g, pl = zip(*[nm.split(" | ") for nm in names])
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a.replace(' X^(5,13)', '')}\ninputs: {b}" for a, b in zip(g, pl)], fontsize=11)
    ax.set_xlim(0, 1.35)
    ax.set_xlabel("test accuracy at the first depth that reaches the read-out")
    ax.set_title("Where the inputs sit matters as much as the wiring")
    fig.text(0.01, 0.01, "Inputs packed in a ball of the graph reach the far side one layer later (prime graph) or only partly "
             "(random graph: 52%). Scattered inputs make both graphs identical.", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return _finish(fig, path)


def f3_coverage(res, path):
    o = res["O4"]["cases"]
    plt = _plt()
    fig, axs = plt.subplots(1, len(o), figsize=(17, 5.8), dpi=110, sharey=True)
    axs = np.atleast_1d(axs)
    for ax, (name, rows) in zip(axs, o.items()):
        L = [r["L"] for r in rows]
        ax.plot(L, [r["acc"] for r in rows], "o-", color=ORANGE, lw=2.4, label="deep sparse net")
        ax.plot(L, [r["probe"] for r in rows], "s--", color=AQUA, lw=1.8, label="prediction: linear model on covered pixels only")
        ax2 = ax.twinx()
        ax2.bar(L, [r["cover"] for r in rows], color=FAINT, width=0.6, zorder=0)
        ax2.set_ylim(0, 3.2)
        ax2.set_yticks([])
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_title(name.replace(", ", "\n"), fontsize=13)
        ax.set_xlabel("layers")
        ax.axhline(0.1, color=MUTED, lw=1, ls=":")
        for r in rows[:: max(1, len(rows) // 3)]:
            ax2.text(r["L"], r["cover"] + 0.05, f"{r['cover']:.0%}", ha="center", color=MUTED, fontsize=9)
    axs[0].set_ylabel("test accuracy")
    axs[0].set_ylim(0, 1.03)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h + [plt.Rectangle((0, 0), 1, 1, color=FAINT)], l + ["share of input pixels inside the read-out cones"],
               loc="upper right", ncol=3, fontsize=11)
    fig.suptitle("How high the jump goes = how many input pixels the read-out can see",
                 x=0.01, ha="left", color=INK, fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return _finish(fig, path)


def f4_tasks(res, path):
    o = res["O7"]["rows"]
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 6.6), dpi=110, gridspec_kw=dict(width_ratios=[1.35, 1]))
    cols = [BLUE, ORANGE, AQUA, YELLOW, INK]
    plain = [(k, r) for k, r in o.items() if not k.startswith("xor")]
    for c, (name, r) in zip(cols, plain):
        Ls = _ints(r["acc"])
        x = [L - r["pred"] for L in Ls]
        top = max(r["acc"].values())
        acc = [(r["acc"][str(L)] - r["chance"]) / max(1e-9, top - r["chance"]) for L in Ls]
        lab = {"teacher": "random teacher (all 64 inputs)", "digits": "digits (64 pixels)",
               "cancer": "breast cancer (30 measurements)"}.get(name, name)
        if name.startswith("pixel"):
            lab = f"only input {name[5:]} matters"
        ax.plot(x, acc, "o-", color=c, lw=2.2, label=f"{lab}: predicted {r['pred']}, observed {r['onset']}")
    ax.axvline(0, color=MUTED, ls=":")
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel("layers minus the depth predicted from the graph")
    ax.set_ylabel("accuracy above chance (0 = chance, 1 = best)")
    ax.set_title("Onset predicted before training: 5 of 5 tasks")
    ax.legend(loc="center left", fontsize=10)
    xo = {k: r for k, r in res.get("O8", {}).items() if k.startswith("xor")}
    for c, (name, r) in zip((RED, ORANGE), xo.items()):
        Ls = _ints(r["acc"])
        a_, b_ = name[3:].split("_")
        bx.plot(Ls, [r["acc_bias"][str(L)] for L in Ls], "o-", color=c, lw=2.4,
                label=f"inputs {a_} & {b_}, with biases (both seen by one neuron at {r['joint_cone']})")
        bx.plot(Ls, [r["acc"][str(L)] for L in Ls], "x:", color=c, lw=1.4, alpha=0.8, label=f"inputs {a_} & {b_}, no biases")
        bx.axvline(r["joint_cone"], color=c, ls=":", lw=1)
    if "direct" in res.get("O8", {}):
        d = res["O8"]["direct"]
        bx.axhline(d["bias"], color=AQUA, lw=1.5, ls="-.", label=f"both inputs wired straight to the read-out, biases: {d['bias']:.0%}")
    bx.axhline(0.5, color=MUTED, lw=1, ls=":")
    bx.set_ylim(0.3, 1.05)
    bx.set_xlabel("layers")
    bx.set_ylabel("test accuracy")
    bx.set_title("XOR needs biases, then one layer past contact")
    bx.legend(loc="upper left", fontsize=9.5)
    fig.text(0.01, 0.01, f"Random 4-regular graph, {res['O7']['n']:,} neurons, tanh. Single-input tasks switch on at that input's distance to the read-out. "
             "A bias-free tanh net is an odd function, XOR is even.", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return _finish(fig, path)


def f5_size(res, path):
    o = res["O3"]["rows"]
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), dpi=110)
    ax = axs[0]
    for r in o:
        if r["onset"] is None:
            continue
        col = YELLOW if r["graph"].startswith("LPS") else BLUE
        jit = (hash((r["n"], r["k"])) % 7 - 3) * 0.03
        ax.scatter(r["d_min"] + jit, r["onset"] + jit, s=70, color=col, edgecolor=BG, zorder=3)
    m = max(r["d_min"] for r in o) + 1
    ax.plot([0, m], [0, m], color=MUTED, ls="--")
    ax.set_xlabel("graph distance input → read-out (computed before training)")
    ax.set_ylabel("measured onset depth")
    ax.set_title("Onset = distance, every graph")
    ax.scatter([], [], color=BLUE, label="random k-regular, n = 512-8,192, k = 4-16")
    ax.scatter([], [], color=YELLOW, label="LPS prime graphs")
    ax.legend(loc="upper left", fontsize=10)
    ax = axs[1]
    rr = [r for r in o if r["graph"] == "random"]
    for k, c in zip(sorted({r["k"] for r in rr}), (RED, ORANGE, AQUA, BLUE)):
        rs = sorted([r for r in rr if r["k"] == k], key=lambda r: r["n"])
        ax.plot([r["n"] for r in rs], [r["d_min"] for r in rs], "o-", color=c, lw=2, label=f"k = {k}")
        ax.plot([r["n"] for r in rs], [predict_onset(r["n"], r["k"]) for r in rs], "x", color=c, ms=11, mew=2)
    for r in o:
        if r["graph"].startswith("LPS"):
            ax.scatter(r["n"], r["d_min"], marker="*", s=160, color=YELLOW, zorder=4)
            ax.annotate(r["graph"].replace("LPS ", ""), (r["n"], r["d_min"]), xytext=(6, 6), textcoords="offset points",
                        color=YELLOW, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("neurons n")
    ax.set_ylabel("onset depth")
    ax.set_title("Formula (×) = measured onset (o)")
    ax.legend(fontsize=10)
    fig.tight_layout()
    return _finish(fig, path)


def f6_window(res, path):
    o = res["O5"]
    plt = _plt()
    rows = list(o["rows"].values())
    depths = o["depths"]
    M = np.array([[r["acc"][str(L)] for L in depths] for r in rows])
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=110)
    im = ax.imshow(M, cmap="magma", vmin=o["chance"], vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", color=BG if M[i, j] > 0.7 else INK, fontsize=11)
    ax.set_xticks(range(len(depths)))
    ax.set_xticklabels(depths)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['act']}  gain {r['gain']:g}   (χ₁ = {r['chi1']:.2f})" for r in rows], fontsize=11)
    ax.axhline(5.5, color=BG, lw=4)
    ax.set_xlabel("number of sparse layers (onset is at 3)")
    ax.set_title("How deep can it go before training breaks?")
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("test accuracy")
    fig.text(0.01, 0.01, "χ₁ = mean-field slope (Poole et al. 2016): < 1 ordered, = 1 edge of chaos, > 1 chaotic. Random 6-regular, 2,184 neurons, Adam, 15 epochs.",
             color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return _finish(fig, path)


def f7_cones(res, path):
    o = res["O1"]["rows"]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=110)
    for name, r in o.items():
        Ls = _ints(r["reach"])
        ax.plot(Ls, [r["reach"][str(L)] for L in Ls], "o-", color=GCOL[name], lw=2.2, label=SHORT[name])
    ax.set_xlabel("layers")
    ax.set_ylabel("share of read-out neurons that see any input")
    ax.set_title("Light cone: expanders flood the read-out within two layers")
    ax.legend(loc="center right")
    fig.tight_layout()
    return _finish(fig, path)


def make_all(res, out):
    os.makedirs(out, exist_ok=True)
    fs = [("s01_onset.jpg", f1_replicate), ("s02_placement.jpg", f2_placement), ("s03_cones.jpg", f7_cones),
          ("s04_coverage.jpg", f3_coverage), ("s05_tasks.jpg", f4_tasks), ("s06_size_degree.jpg", f5_size),
          ("s07_depth_window.jpg", f6_window)]
    return [fn(res, os.path.join(out, name)) for name, fn in fs]
