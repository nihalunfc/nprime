"""Figure for the review paper on the quantity of time (docs/paper/time-review).

Every number below is copied from a results file or paper of the N Prime study; the
source is named next to each value. Run: python -m nprime.paper_time_review --out DIR
"""
import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GAMMA = 0.5772156649015329
LIMIT = math.exp(GAMMA - 1)  # e^{gamma-1} = 0.655220

# N_T / pi(N) for the primes read as a clock.
PRIME_CLOCK = [
    (1e7, 0.741876, "TR_time_rerun.json"),
    (1e8, 0.732927, "TR_time_rerun.json"),
    (1e9, 0.725441, "TR_time_rerun.json"),
    (4e9, 0.7217, "Q1_quantity_of_time.json"),
    (1e10, 0.71941, "Q1b_predictions.json (forecast registered first)"),
    (1e11, 0.71442, "Q1b_predictions.json (forecast registered first)"),
    (1e12, 0.710205, "PRIMECLOCK check (forecast registered first)"),
    (1e13, 0.706598, "PRIMECLOCK_1E13 (forecast registered first)"),
    (1e14, 0.703472, "F1_forecasts_big.json (forecast registered first)"),
    (4e18, 0.693158, "TT_checks.json, TT13 (forecast registered first)"),
]

# Verdicts of registered criteria, per study (pass, partial, fail, other).
VERDICTS = [
    ("Ten predictions P1-P10", 5, 4, 0, 1),   # TIME_THEORY.md sec. 9; other = P10 withdrawn
    ("TT, thirteen tests", 6, 5, 1, 1),        # TT_verdicts.json; other = TT8 run as TC
    ("K2, ice cores", 5, 0, 1, 1),             # ARCHIVES.md; other = P6 varves not tested
    ("PSR1, pulsars", 2, 0, 4, 0),             # PULSAR_CLOCK.md
    ("LC1, living clocks", 0, 1, 3, 0),        # LIVING_CLOCKS.md
    ("Z3, zero clock", 1, 0, 0, 0),            # ZERO_CLOCK.md
    ("TC, brain currencies", 0, 0, 0, 1),      # inconclusive
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.05, 1]})

    xs = [math.log10(x) for x, _, _ in PRIME_CLOCK]
    ys = [y for _, y, _ in PRIME_CLOCK]
    pre = [i for i, (_, _, s) in enumerate(PRIME_CLOCK) if "registered" in s]
    post = [i for i in range(len(xs)) if i not in pre]
    ax1.plot(xs, ys, color="#888888", lw=1, zorder=1)
    ax1.scatter([xs[i] for i in post], [ys[i] for i in post], s=28, color="#338ced", zorder=2,
                label="computed")
    ax1.scatter([xs[i] for i in pre], [ys[i] for i in pre], s=34, color="#e76624", marker="D", zorder=3,
                label="forecast registered first: hit")
    ax1.axhline(LIMIT, color="#00a888", ls="--", lw=1.2, label=r"limit $e^{\gamma-1}=0.6552$")
    ax1.set_xlabel(r"$\log_{10} N$")
    ax1.set_ylabel(r"$N_T/\pi(N)$")
    ax1.set_title("(a) The primes read as a clock", fontsize=10, loc="left")
    ax1.set_ylim(0.64, 0.75)
    ax1.legend(fontsize=8, frameon=False, loc="upper right")

    cols = ["#00a888", "#e7b024", "#eb6263", "#aaaaaa"]
    labs = ["held", "in part", "failed", "inconclusive / withdrawn / not run"]
    names = [v[0] for v in VERDICTS][::-1]
    left = [0] * len(names)
    rows = VERDICTS[::-1]
    for k in range(4):
        vals = [r[k + 1] for r in rows]
        ax2.barh(names, vals, left=left, color=cols[k], label=labs[k], edgecolor="white")
        left = [l + v for l, v in zip(left, vals)]
    ax2.set_xlabel("registered criteria")
    ax2.set_title("(b) Registered tests of the theory", fontsize=10, loc="left")
    ax2.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax2.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"review_fig1.{ext}"), dpi=200)
    print("written", a.out)


if __name__ == "__main__":
    main()
