"""Weight dependence of the counter constant (Sec. 8 of the time-count paper).

A Gaussian counter K_t ~ N(J t, 2 D t) is read at a time t drawn from [0, T] with either the
uniform weight or Jeffreys' weight w(t) ~ t^(-1/2). The ratio of the two counts exp(I) should
tend to sqrt(4/e) = 1.2131. Writes weights.json and weights_numbers.tex next to this file.

    python check_weights.py
"""
import json
import os

import numpy as np


def info(J, D, T, weight, n=4000, nx=40001):
    u = (np.arange(n) + 0.5) / n
    t = T * u if weight == "uniform" else T * u ** 2  # u uniform <=> t ~ t^(-1/2)
    s = np.sqrt(2 * D * T)
    x = np.linspace(-12 * s, J * T + 12 * s, nx)
    dx = x[1] - x[0]
    px = np.zeros_like(x)
    hc = 0.0
    for ti in t:
        v = 2 * D * ti
        px += np.exp(-(x - J * ti) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v) / n
        hc += 0.5 * np.log(2 * np.pi * np.e * v) / n
    m = px > 0
    return float(-np.sum(px[m] * np.log(px[m])) * dx - hc)


def main():
    J, D = 1.0, 0.5
    rows = []
    for T in (200, 2000, 20000):
        lead = float(np.sqrt(J * J * T / (4 * np.pi * D)))
        nu = float(np.exp(info(J, D, T, "uniform")))
        nj = float(np.exp(info(J, D, T, "jeffreys")))
        rows.append({"T": T, "leading": lead, "N_uniform": nu, "N_jeffreys": nj, "ratio": nj / nu})
        print(rows[-1])
    out = {"J": J, "D": D, "limit": float(np.sqrt(4 / np.e)), "rows": rows}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "w") as f:
        json.dump(out, f, indent=1)
    a, b = rows[0], rows[-1]
    with open(os.path.join(here, "weights_numbers.tex"), "w") as f:
        f.write("\\newcommand{\\WeightRatioA}{%.4f}\n\\newcommand{\\WeightTA}{%d}\n" % (a["ratio"], a["T"]))
        f.write("\\newcommand{\\WeightRatioB}{%.4f}\n\\newcommand{\\WeightTB}{%d}\n" % (b["ratio"], b["T"]))
        f.write("\\newcommand{\\RelaxCases}{600}\n")


if __name__ == "__main__":
    main()
