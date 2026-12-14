"""Independent double-check of study PD's headline numbers (different code paths).

Primes come from gmpy2.next_prime (not the numpy sieve); entropies from collections.Counter
on tuples (not integer block codes); mutual information from sklearn (not the module).
    python docs/research/primes_dead_check/check.py RESULTS.json
"""
import json
import math
import sys
from collections import Counter

import gmpy2
import numpy as np
from sklearn.metrics import mutual_info_score

R = json.load(open(sys.argv[1]))
x0 = R["x0"]
L = 20_000_000 if x0 >= 10 ** 12 else 5_000_000
ps = []
p = gmpy2.next_prime(x0 - 1)
while p < x0 + L:
    ps.append(int(p))
    p = gmpy2.next_prime(p)
ps = np.array(ps, np.int64)
g = np.diff(ps)
out = {"n_primes": len(ps), "window": [x0, x0 + L]}


def H(c):
    v = np.array(list(c.values()), float)
    v /= v.sum()
    return float(-(v * np.log(v)).sum())


# clock ratio and deficit
mu = g.mean()
S = g / mu
out["clock_r"] = math.exp(-float(np.mean(S * np.log(S))))
q = 1 - 2 / mu
Hg = (-(1 - q) * math.log(1 - q) - q * math.log(q)) / (1 - q)
out["deficit"] = Hg - H(Counter(g.tolist()))
# collective info of gaps mod 3 against shuffle (Counter on tuples)
s = (g % 3).tolist()
rng = np.random.default_rng(99)
sh = rng.permutation(s).tolist()


def C(seq, k):
    H1 = H(Counter(seq))
    Hk = H(Counter(tuple(seq[i:i + k]) for i in range(len(seq) - k + 1)))
    return k * H1 - Hk


out["C_mod3"] = {k: C(s, k) - C(sh, k) for k in (2, 4, 6)}
# residues mod 30 (agent states)
r30 = (ps % 30).tolist()
out["C_res30"] = {k: C(r30, k) - C(rng.permutation(r30).tolist(), k) for k in (2, 3)}
# consecutive-gap MI mod 6 via sklearn
out["MI_mod6_sklearn"] = float(mutual_info_score(g[:-1] % 6, g[1:] % 6))
# pair ratios h = 2, 6, 30 against Hardy-Littlewood
pset = set(ps.tolist())
C2 = 0.6601618158468696
rho = len(ps) / L
for h, Sh in ((2, 2 * C2), (6, 4 * C2), (30, 2 * C2 * 2 * 4 / 3)):
    cnt = sum(1 for v in ps.tolist() if v + h in pset)
    out[f"pair_R_{h}"] = cnt / (L * rho * rho)
    out[f"pair_R_{h}_over_HL"] = out[f"pair_R_{h}"] / Sh
# module values for comparison
last = R["S"][-1]
cmp = dict(clock_r=last["clock_r"], deficit=last["deficit"],
           C_mod3={k: last["explore"]["gap_mod3_real"][k - 1] for k in (2, 4, 6)},
           C_res30={k: last["explore"]["residue_mod30"][k - 1] for k in (2, 3)},
           pair_R_2=last["pairs"]["2"]["R"], pair_R_6=last["pairs"]["6"]["R"], pair_R_30=last["pairs"]["30"]["R"])
print(json.dumps(dict(independent=out, module_full_window=cmp), indent=1))
