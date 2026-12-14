"""Study TT, test TT13: the prime clock N_T / pi(N) at N = 4e18 from the complete published
prime-gap histogram (Oliveira e Silva, Herzog, Pardi; table of N(g) below 4e18, mirrored on GitHub).

ln N_T = ln(N - 2) - (1 / (N - 2)) sum_g N(g) g ln g   (t uniform on [2, N]; quantity-of-time L3).
The formula reproduces nprime.quantity_predictions.prime_clock_ratio to 2e-7 at N = 1e8 (the
difference is the partial gap after the last prime).

Run: python -m nprime.tt13_primeclock --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.request

URL = "https://raw.githubusercontent.com/mckoss/prime-scanner/HEAD/oeis/sources/oliveira-silva-gaps.txt"
N = 4 * 10 ** 18
PI_PUBLISHED = 95_676_260_903_887_607
FORECASTS = {  # TIME_TESTS_PREREG.md amendment 2 (fixed before computing)
    "A_frozen_P9": (0.69237, 0.00198),
    "B_prime_continued": (0.69319, 0.00040),
}


def load(path=None):
    if path is None or not os.path.exists(path):
        txt = urllib.request.urlopen(URL, timeout=60).read().decode()
    else:
        txt = open(path).read()
    cnt = {}
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"\s*(\d+)\*?\s+(\S+)\s+(\d+)", line)
        if m:
            cnt[int(m.group(1))] = int(m.group(3))
    return cnt


def run(out, path=None, log=print):
    cnt = load(path)
    ngaps = sum(cnt.values())
    pi = ngaps + 1
    S = math.fsum(c * g * math.log(g) for g, c in cnt.items() if c > 0 and g > 1)
    lnNT = math.log(N - 2) - S / (N - 2)
    ratio = math.exp(lnNT) / pi
    R = dict(test="TT13 prime clock at 4e18", N=N, pi=pi, pi_matches_published=(pi == PI_PUBLISHED),
             max_gap=max(g for g, c in cnt.items() if c > 0), NT=math.exp(lnNT), NT_over_pi=ratio,
             limit_e_gamma_minus_1=math.exp(0.5772156649015329 - 1), source=URL, forecasts={})
    for k, (m, h) in FORECASTS.items():
        R["forecasts"][k] = dict(forecast=m, half_range=h, diff=ratio - m, hit=abs(ratio - m) <= h)
    R["H13_4e18_pass"] = all(v["hit"] for v in R["forecasts"].values())
    R["registered_heights_1e15_1e16_1e18"] = "limit: histograms not reachable (sweet.ua.pt outside the sandbox network)"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "TT13_primeclock.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    log(json.dumps(R, indent=1))
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_out")
    ap.add_argument("--table", default=None)
    a = ap.parse_args()
    run(a.out, a.table)
