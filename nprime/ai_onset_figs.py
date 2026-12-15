"""Figures and summary JSON for study AI1 (AI ability onset at one nat).

python -m nprime.ai_onset_figs --runs RUNDIR --bb BBDIR(json) --bblogs LOGDIR --py PYDIR --out OUTDIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from nprime.ai_onset import (all_or_none_C, bb_copy_share, family_verdicts, h6, pythia_jumps)

COL = {"add": "#2a6f97", "grok": "#c0392b", "ind": "#6a994e", "sel": "#8e44ad"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--bb", required=True)
    ap.add_argument("--bblogs", default=None)
    ap.add_argument("--py", required=True)
    ap.add_argument("--pyroot", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(a.out, exist_ok=True)

    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.runs, "*.json")))]
    fam = family_verdicts(runs)
    bb = json.load(open(os.path.join(a.bb, "bigbench_T0.json")))
    py = json.load(open(os.path.join(a.py, "pythia.json")))
    H6 = h6(bb)
    copy = bb_copy_share(a.bblogs) if a.bblogs else None

    # ---- fig 1: own models, EM, prod q, C vs step
    fig, ax = plt.subplots(2, 4, figsize=(13, 5.2), sharex="col")
    for k, f in enumerate(("add", "grok", "ind", "sel")):
        rs = [r for r in runs if r["family"] == f]
        if not rs:
            continue
        for r in rs:
            st = [h["step"] for h in r["hist"]]
            lab = f"d={r['d']} s={r['seed']}" if f == "add" else f"seed {r['seed']}"
            ax[0, k].plot(st, [h["tf"]["em"] for h in r["hist"]], lw=1, alpha=.8)
            ax[1, k].plot(st, [h["tf"]["C"] for h in r["hist"]], lw=1, alpha=.8, label=lab)
            if f == "sel":
                ax[1, k].plot(st, [h["ar"]["C"] for h in r["hist"]], lw=1.2, ls="--", alpha=.9,
                              label=f"seed {r['seed']}, own answers fed back")
        r0 = rs[0]
        st = [h["step"] for h in r0["hist"]]
        ax[0, k].plot(st, [h["tf"]["prod"] for h in r0["hist"]], "k--", lw=.8, label="independent parts (run 1)")
        ax[1, k].axhline(1, color="k", ls=":", lw=.8)
        ax[0, k].set_title({"add": "ADD: 3-digit addition (L=4)", "grok": "GROK: mod-97, 7 bit heads (L=7)",
                            "ind": "IND: induction copy (L=7)",
                            "sel": "SEL control: copy A or B (L=5)"}[f])
        ax[0, k].set_ylabel("exact match")
        ax[1, k].set_ylabel("collective info C (nats)")
        ax[1, k].set_xlabel("training step")
        ax[0, k].legend(fontsize=6, frameon=False)
        if f == "ind":
            ax[1, k].set_xlim(0, 300)
        if f in ("add", "sel"):
            ax[1, k].legend(fontsize=5, frameon=False, ncol=1 if f == "sel" else 2)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "ai1_own_models.png"), dpi=160)
    fig.savefig(os.path.join(a.out, "ai1_own_models.pdf"))
    plt.close(fig)

    # ---- fig 2: BIG-bench C vs size, by L; copy share
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
    cmap = plt.get_cmap("viridis")
    for e in bb:
        if e["shots"] != 3:
            continue
        x = [r["params"] for r in e["rows"]]
        ax[0].plot(x, [r["C"] for r in e["rows"]], color=cmap(min(e["L"], 10) / 10), lw=1, alpha=.8)
        ax[1].plot(x, [r["em"] for r in e["rows"]], color=cmap(min(e["L"], 10) / 10), lw=1, alpha=.8)
    for i in (0, 1):
        ax[i].set_xscale("log")
        ax[i].set_xlabel("BIG-G parameters")
    ax[0].axhline(1, color="k", ls=":", lw=.8)
    ax[0].set_ylabel("collective info C (nats)")
    ax[1].set_ylabel("exact match (3-shot)")
    ax[0].set_title("BIG-bench arithmetic, colour = answer length L")
    if copy:
        sz = list(copy)
        from nprime.ai_onset import BIGG_PARAMS
        xs = [BIGG_PARAMS[s] for s in sz]
        ax[2].plot(xs, [copy[s]["first_choice"] for s in sz], "o-", ms=3, label="answer = first listed choice")
        ax[2].plot(xs, [copy[s]["any_choice"] for s in sz], "s-", ms=3, label="answer = any listed choice")
        ax[2].plot(xs, [copy[s]["em_when_target_not_first"] for s in sz], "^-", ms=3,
                   label="exact match when the right\nanswer is not listed first")
        ax[2].set_xscale("log")
        ax[2].set_xlabel("BIG-G parameters")
        ax[2].legend(fontsize=6, frameon=False)
        ax[2].set_title("What the generated answers are")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "ai1_bigbench.png"), dpi=160)
    fig.savefig(os.path.join(a.out, "ai1_bigbench.pdf"))
    plt.close(fig)

    # ---- fig 3: peak C vs L against the all-or-none ceiling
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    Ls = np.arange(1, 11)
    ax.plot(Ls, (Ls - 1) * np.log(2), "k-", lw=1, label="ceiling (L-1) ln 2 (proven; reached only by all-or-none at 50%)")
    for e in bb:
        if e["shots"] != 3:
            continue
        ax.plot(e["L"] + np.random.default_rng(len(e["subtask"])).uniform(-.15, .15),
                max(r["C"] for r in e["rows"]), "o", color="#888", ms=3)
    for f in ("add", "grok", "ind"):
        for v in fam.get(f, {}).get("runs", []):
            ax.plot(v["L"], v["maxC"], "D", color=COL[f], ms=4)
    for r in runs:
        if r["family"] == "sel":
            ax.plot(5, max(h["ar"]["C"] for h in r["hist"]), "*", color=COL["sel"], ms=7)
    ax.plot([], [], "*", color=COL["sel"], ms=7, label="SEL control, own answers fed back")
    ax.plot([], [], "o", color="#888", ms=3, label="BIG-bench sub-task (max over sizes)")
    for f in ("add", "grok", "ind"):
        ax.plot([], [], "D", color=COL[f], ms=4, label=f"own {f.upper()} runs (max over steps)")
    ax.axhline(1, color="k", ls=":", lw=.8)
    ax.set_xlabel("parts per answer L")
    ax.set_ylabel("peak collective info (nats)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "ai1_ceiling.png"), dpi=160)
    fig.savefig(os.path.join(a.out, "ai1_ceiling.pdf"))
    plt.close(fig)

    # ---- fig 4: Pythia
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
    p = np.array(py["H7a"]["points"])
    ax[0].plot(p[:, 0], p[:, 1], ".", ms=3, color="#2a6f97")
    xs = np.linspace(p[:, 0].min(), p[:, 0].max(), 200)
    lo, hi, x0, w = py["H7a"]["params"]
    ax[0].plot(xs, lo + (hi - lo) / (1 + np.exp(-(xs - x0) / w)), "k-", lw=1)
    ax[0].set_xlabel("LAMBADA ln(perplexity)  (nats per token)")
    ax[0].set_ylabel("LAMBADA accuracy")
    ax[0].set_title(f"16 Pythia models x checkpoints, R² = {py['H7a']['R2']:.4f}")
    for t, v in py["H7b"]["tasks"].items():
        q = np.array(v["points"])
        o = np.argsort(q[:, 0])
        ax[1].plot(q[o, 0], q[o, 1], ".", ms=2, label=t)
    ax[1].set_xlabel("log10 training compute (FLOP)")
    ax[1].set_ylabel("zero-shot accuracy")
    ax[1].legend(fontsize=5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "ai1_pythia.png"), dpi=160)
    fig.savefig(os.path.join(a.out, "ai1_pythia.pdf"))
    plt.close(fig)

    def strip(e):
        return {k: v for k, v in e.items() if k != "points"}
    summary = dict(
        families={f: {k: v for k, v in e.items()} for f, e in fam.items()},
        H6=H6, copy_share=copy,
        H7a=strip(py["H7a"]),
        H7b=dict(n_smooth=py["H7b"]["n_smooth"], passed=py["H7b"]["passed"],
                 tasks={t: strip(v) for t, v in py["H7b"]["tasks"].items()}),
        bigbench_3shot=[dict(subtask=e["subtask"], L=e["L"],
                             rows=[{k: r[k] for k in ("size", "n", "em", "prod", "C", "C_floor", "TC")} for r in e["rows"]])
                        for e in bb if e["shots"] == 3],
        pythia_jumps=({k: v for k, v in pythia_jumps(a.pyroot).items() if k != "curves"} if a.pyroot else None),
        aon_ceiling={L: (L - 1) * np.log(2) for L in range(1, 11)},
    )
    sel = [r for r in runs if r["family"] == "sel"]
    summary["sel_control"] = [dict(seed=r["seed"], max_C_teacher=max(h["tf"]["C"] for h in r["hist"]),
                                   max_C_fed_back=max(h["ar"]["C"] for h in r["hist"]),
                                   final_em=r["hist"][-1]["ar"]["em"], final_C_fed_back=r["hist"][-1]["ar"]["C"],
                                   final_pickA=r["hist"][-1]["pickA"], final_pickB=r["hist"][-1]["pickB"]) for r in sel]
    h1 = [f for f in fam if f != "sel" and fam[f]["H1"]["passed"]]
    cond1 = len(h1) >= 2
    cond2 = H6["passed"]
    summary["overall"] = ("supported" if cond1 and cond2 else
                          "partly supported" if (cond1 or cond2) else "not supported")
    with open(os.path.join(a.out, "AI1_ai_onset.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps({f: {k: fam[f][k] for k in fam[f] if k != "runs"} for f in fam}, indent=1))
    print("H6", H6["k"], H6["n"], H6["passed"], "overall", summary["overall"])


if __name__ == "__main__":
    main()
