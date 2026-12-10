"""Two-loop flow of the constants (emergent-gravity page, open part).

Repeats the "nats forgotten" test of study G2 (R7 in emergent_gravity.py) with two-loop beta
functions: gauge couplings at full two loops (Machacek-Vaughn coefficients, GUT-normalised g1,
top Yukawa contributions), top Yukawa at two loops, and the Higgs quartic at two loops keeping the
terms built from lambda, y_t and g3 (the electroweak two-loop terms of beta_lambda, which are
numerically small, are left out and named as the approximation). Normalisation V = lambda (H^+H)^2,
m_H^2 = 2 lambda v^2.

Checks: lambda(M_Pl) = 0 gives m_H = 126 GeV at two loops in Shaposhnikov and Wetterich (2010);
the one-loop value here is 134 GeV.

    python -m nprime.constants_twoloop -> docs/results/G2_constants_twoloop.json
"""
import json
import math
from pathlib import Path

import numpy as np

from .emergent_gravity import MT, MPL, VEV, SM_IR, NAMES, _beta as _beta1

K = 1 / (16 * math.pi ** 2)
B2 = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12], [11 / 10, 9 / 2, -26]])
DT = np.array([17 / 10, 3 / 2, 2])


def beta2(t, y):
    g1, g2, g3, yt, lam = y
    b1 = np.array(_beta1(t, y), float)
    g = np.array([g1, g2, g3])
    gg = g ** 2
    two_g = K * K * g ** 3 * (B2 @ gg - DT * yt ** 2)
    two_yt = K * K * yt * (-12 * yt ** 4 + yt ** 2 * (36 * g3 ** 2 + 225 / 16 * g2 ** 2 + 393 / 80 * g1 ** 2 - 12 * lam)
                           + 6 * lam ** 2 - 108 * g3 ** 4 - 23 / 4 * g2 ** 4 + 1187 / 600 * g1 ** 4
                           + 9 * g2 ** 2 * g3 ** 2 + 19 / 15 * g1 ** 2 * g3 ** 2 - 27 / 20 * g1 ** 2 * g2 ** 2)
    two_lam = K * K * (-312 * lam ** 3 - 144 * lam ** 2 * yt ** 2 - 3 * lam * yt ** 4 + 30 * yt ** 6
                       + 80 * lam * g3 ** 2 * yt ** 2 - 32 * g3 ** 2 * yt ** 4)
    return list(b1 + np.r_[two_g, two_yt, two_lam])


def _blow(t, y):
    return 6 - np.max(np.abs(y))


_blow.terminal = True


def run_flow(y0, t0, t1, beta):
    from scipy.integrate import solve_ivp
    with np.errstate(all="ignore"):
        s = solve_ivp(beta, (t0, t1), y0, rtol=1e-9, atol=1e-12, method="LSODA", events=_blow)
    return s.y[:, -1] if (s.success and s.status == 0) else np.full(5, np.nan)


def forgetting(beta, n=200):
    T = math.log(MPL / MT)
    UV = run_flow(SM_IR, 0, T, beta)
    ranges = [(0.2, 3.0), (0.3, 0.7), (0.42, 0.56), (0.1, 5.0), (0.003, 1.0)]
    rows = []
    for i, (lo, hi) in enumerate(ranges):
        xs = np.exp(np.linspace(math.log(lo), math.log(hi), n))
        out = []
        for x in xs:
            y = UV.copy(); y[i] = x
            out.append(run_flow(y, T, 0, beta)[i])
        out = np.array(out)
        ok = np.isfinite(out) & (out > 0)
        der = np.gradient(np.log(out[ok]), np.log(xs[ok]))
        rows.append(dict(name=NAMES[i], forgotten_nats=float(-np.mean(np.log(np.abs(der))))))
    y = UV.copy(); y[4] = 0.0
    lam0 = run_flow(y, T, 0, beta)[4]
    y = UV.copy(); y[3] = 5.0
    ytq = run_flow(y, T, 0, beta)[3]
    return dict(uv=dict(zip(NAMES, map(float, UV))), rows=rows,
                mH_from_lambda_uv_zero=float(math.sqrt(2 * lam0) * VEV) if lam0 > 0 else None,
                top_fixed_point_mt=float(ytq * VEV / math.sqrt(2)))


def main():
    one = forgetting(_beta1)
    two = forgetting(beta2)
    res = dict(one_loop=one, two_loop=two,
               approximation="two-loop beta_lambda keeps lambda, y_t and g3 terms only")
    out = Path(__file__).resolve().parents[1] / "docs" / "results" / "G2_constants_twoloop.json"
    out.write_text(json.dumps(res, indent=1))
    for a, b in zip(one["rows"], two["rows"]):
        print(a["name"], round(a["forgotten_nats"], 2), round(b["forgotten_nats"], 2))
    print("mH", one["mH_from_lambda_uv_zero"], two["mH_from_lambda_uv_zero"])
    print("top", one["top_fixed_point_mt"], two["top_fixed_point_mt"])
    print("uv", one["uv"], two["uv"])


if __name__ == "__main__":
    main()
