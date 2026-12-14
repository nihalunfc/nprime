"""Figure for the time-routes paper (studies PR, QD1, NR). python -m nprime.paper_time_routes --out docs/paper/time-routes/figs"""
import argparse, json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(out):
    os.makedirs(out, exist_ok=True)
    Q = json.load(open("docs/results/QD1_qdot_clock.json"))
    P = json.load(open("docs/results/PR_partial_readout.json"))
    N = json.load(open("docs/results/NR_time_routes.json"))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    # (a) quantum-dot clock
    rows = Q["rows"]
    bias = lambda r: 0.0 if r["bias_folder"] == "0 bias" else float(r["bias_folder"].split()[0])
    for T, mk in (("T60", "o"), ("T300", "s")):
        x = [bias(r) for r in rows]
        ax[0].scatter(x, [r[T]["A"]["NT_data"] for r in rows], marker=mk, s=18, color="#1f5fa8", label=f"jump record, {T[1:]} s")
        ax[0].scatter(x, [r[T]["K"]["NT_data"] for r in rows], marker=mk, s=18, facecolors="none", edgecolors="#c0392b", label=f"net counter, {T[1:]} s")
        ax[0].scatter(x, [r[T]["K"]["ceiling_clock"] for r in rows], marker="_", s=60, color="0.3")
    ax[0].set_yscale("log"); ax[0].set_xlabel("relative DQD bias (mV)"); ax[0].set_ylabel(r"$N_T$")
    ax[0].set_title("(a) quantum-dot clock (Wadhia et al. 2025)", fontsize=9)
    ax[0].legend(fontsize=6.5, loc="upper left"); ax[0].text(0.42, 0.93, "dashes: clockwork-only ceiling", fontsize=7, color="0.3", transform=ax[0].transAxes)
    # (b) partial readouts: adversarial rises
    adv = P["adversarial"]
    ax[1].bar(range(len(adv)), [a["max_rise"] for a in adv], color=["#7fb3d5" if a["d"] == 3 else "#2e86c1" if a["d"] == 4 else "#1b4f72" for a in adv])
    ax[1].axhline(0.1, ls="--", color="#c0392b", lw=1); ax[1].text(0.1, 0.105, "registered guess", color="#c0392b", fontsize=7)
    ax[1].set_xticks(range(len(adv))); ax[1].set_xticklabels([f"d={a['d']}" for a in adv], fontsize=7, rotation=45)
    ax[1].set_ylabel("largest one-step rise of read count (nats)")
    ax[1].set_title("(b) partial readouts: rises stay under $V$ and $H$", fontsize=9)
    # (c) timing-error certificate
    cr = [r for r in N["NR1"]["rows"] if r["kind"] == "counter"]
    ax[2].scatter([r["NT"] for r in cr], [math.exp(r["lnNT_lb_opt"]) / r["NT"] for r in cr], color="#1f5fa8", s=20, label="best decoder")
    ax[2].scatter([r["NT"] for r in cr], [math.exp(r["lnNT_lb_naive"]) / r["NT"] for r in cr], color="#e67e22", s=20, marker="^", label=r"naive $K/J$")
    rl = [r for r in N["NR1"]["rows"] if r["kind"].startswith("relax") and r["NT"] > 1.05]
    ax[2].scatter([r["NT"] for r in rl], [math.exp(r["lnNT_lb_opt"]) / r["NT"] for r in rl], color="0.6", s=6, label="relaxations")
    ax[2].set_xscale("log"); ax[2].set_ylim(0.5, 1.02); ax[2].set_xlabel(r"exact $N_T$"); ax[2].set_ylabel("certified / exact")
    ax[2].set_title("(c) timing error certifies instants", fontsize=9); ax[2].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"routes.{ext}"), dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="docs/paper/time-routes/figs")
    main(ap.parse_args().out)
