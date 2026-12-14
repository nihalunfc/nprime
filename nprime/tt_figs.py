"""Figures for study TT (thirteen tests of the entropy-time theory).

Run: python -m nprime.tt_figs --res DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#888888"


def load(d, name):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_board(verdicts, out):
    colors = {"works": GREEN, "partial": ORANGE, "fails": RED, "limit": GREY, "elsewhere": "#bbbbbb"}
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for i, (tid, name, v) in enumerate(verdicts):
        y = len(verdicts) - i
        ax.add_patch(plt.Rectangle((0, y - 0.42), 1, 0.84, color=colors[v]))
        ax.text(0.5, y, v, ha="center", va="center", fontsize=8, color="white", weight="bold")
        ax.text(1.1, y, f"{tid}  {name}", va="center", fontsize=8.5)
    ax.set_xlim(0, 5.4); ax.set_ylim(0.3, len(verdicts) + 0.7); ax.axis("off")
    ax.set_title("Thirteen tests of the entropy-time theory: verdicts", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "tt_board.png"), dpi=160); plt.close(fig)


def fig_panels(res, out):
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
    # TT2
    q = load(res, "TT2_quantum.json")
    ax = axs[0, 0]
    if q:
        rows = [t for t in q["H2b_table"] if t["quantum"] is not None]
        x = range(len(rows))
        ax.bar([i - 0.25 for i in x], [t["quantum"] for t in rows], 0.25, color=BLUE, label="quantum")
        ax.bar(list(x), [t["classical_driven"] or 0 for t in rows], 0.25, color=ORANGE, label="classical driven")
        ax.bar([i + 0.25 for i in x], [t["classical_db"] or 0 for t in rows], 0.25, color=GREY, label="classical reversible")
        ax.set_xticks(list(x)); ax.set_xticklabels([f"d={t['d']}, {t['D0_bin'][0]}-{t['D0_bin'][1]}" for t in rows], fontsize=6, rotation=60, ha="right")
        ax.set_ylabel(r"best $\ln N_T / D(\rho_0\|\sigma)$"); ax.legend(fontsize=7)
        ax.set_title("TT2: coherence buys more instants per nat", fontsize=9)
    # TT3
    m = load(res, "TT3_memory.json")
    ax = axs[0, 1]
    if m:
        for r, c in zip(m["renewal"], [GREY, RED, ORANGE, BLUE, GREEN]):
            ax.loglog(r["T"], r["NT"], "o-", color=c, label=f"α={r['alpha']}: {r['exponent']:.2f} (pred {r['predicted']:.2f})")
        ax.set_xlabel("T"); ax.set_ylabel(r"$N_T$"); ax.legend(fontsize=6.5)
        ax.set_title("TT3: heavy-tailed waiting times", fontsize=9)
    # TT4
    r4 = load(res, "TT4_relativity.json")
    ax = axs[0, 2]
    if r4:
        f = r4["H4c"]["far"]
        ax.semilogx([x["T_far"] for x in f], [x["N_far"] for x in f], "o-", color=BLUE, label="distant observer")
        ax.axhline(r4["H4c"]["N_own"], color=ORANGE, ls="--", label="clock's own count")
        ax.set_xlabel(r"distant time $T_{far}$ ($r_s/c$)"); ax.set_ylabel(r"$N_T$"); ax.legend(fontsize=7)
        ax.set_title("TT4: a falling clock seen from afar", fontsize=9)
    # TT5
    lit = load(res, "TT_literature.json")
    ax = axs[1, 0]
    if lit:
        rows = lit["TT5"]["rows"]
        ax.loglog([r["Q"] for r in rows], [r["eta"] for r in rows], "o", color=BLUE)
        for i, r in enumerate(rows):
            if "lattice" in r["clock"] and "Yb" in r["clock"]:
                continue
            lbl = "optical clocks" if ("lattice" in r["clock"] or "ion" in r["clock"]) else r["clock"].split(" (")[0][:18]
            if lbl == "optical clocks" and "Sr" not in r["clock"]:
                continue
            ax.annotate(lbl, (r["Q"], r["eta"]), fontsize=6, xytext=(-30, 6), textcoords="offset points")
        qq = [1e4, 1e16]
        ax.loglog(qq, [math.sqrt(2 * x) for x in qq], color=RED, ls="--", label=r"resonator bound $\sqrt{2Q}$")
        ax.axhline(1, color=GREY, ls=":", label="counter ceiling")
        ax.set_xlabel("line quality factor Q"); ax.set_ylabel(r"$\eta = N_T/\sqrt{\Sigma/4\pi}$"); ax.legend(fontsize=7)
        ax.set_title("TT5: clocks against the ceilings", fontsize=9)
    # TT9
    t9 = load(res, "TT9_treerings.json")
    ax = axs[1, 1]
    if t9:
        for (s, v), c in zip(t9["sites"].items(), [BLUE, ORANGE, GREEN, RED, GREY, "#8c564b", "#9467bd"]):
            ax.plot([r["w"] for r in v["by_w"]], [r["median_acc"] for r in v["by_w"]], "o-", ms=3, color=c, label=s)
        ax.axhline(0.8, color=GREY, ls=":")
        ax.set_xlabel("rings in the segment w"); ax.set_ylabel("dating accuracy"); ax.legend(fontsize=6)
        ax.set_title("TT9: tree rings are stamped records", fontsize=9)
    # TT13
    p = load(res, "TT13_primeclock.json")
    ax = axs[1, 2]
    if p:
        for i, (k, v) in enumerate(p["forecasts"].items()):
            ax.errorbar([i], [v["forecast"]], yerr=[v["half_range"]], fmt="s", capsize=4, color=[GREY, GREEN][i])
        ax.axhline(p["NT_over_pi"], color=BLUE, label=f"exact {p['NT_over_pi']:.6f}")
        ax.set_ylim(0.6895, 0.6965)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["frozen P9 code", "method B continued"], fontsize=7)
        ax.set_xlim(-0.6, 1.6); ax.set_ylabel(r"$N_T/\pi(N)$ at $4\times10^{18}$"); ax.legend(fontsize=7)
        ax.set_title(r"TT13: prime clock at $4\times10^{18}$ (limit 0.6552)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "tt_panels.png"), dpi=160); plt.close(fig)


VERDICTS = None  # filled by the write-up step (TIME_TESTS.md) and passed in


def run(res, out, verdicts):
    os.makedirs(out, exist_ok=True)
    fig_board(verdicts, out)
    fig_panels(res, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="tt_out")
    ap.add_argument("--out", default="tt_figs")
    ap.add_argument("--verdicts", default=None, help="JSON list of [id, name, verdict]")
    a = ap.parse_args()
    v = json.load(open(a.verdicts)) if a.verdicts else []
    run(a.res, a.out, v)
