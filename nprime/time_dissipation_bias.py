"""Study TD check: how much of the G5 entropy-production number is finite-sample bias?
For every sleep session and state: G5 estimator on up to 8 real 60 s stretches vs the same stretches
shuffled in time (exactly reversible). python -m nprime.time_dissipation_bias SLEEPCACHE G5DIR OUT"""
import glob
import json
import sys

import numpy as np
from scipy.stats import spearmanr

from .sleep_time import SleepSession, entropy_measures, select_units, stretches_from_bouts


def main(cache, g5dir, out):
    rng = np.random.default_rng(20261210)
    rows = []
    for p in sorted(glob.glob(cache + "/*.npz")):
        S = SleepSession(p)
        good = select_units(S)[0]
        if len(good) < 20:
            continue
        Xs = {}
        for st in ("wake", "nrem", "rem"):
            strs = stretches_from_bouts(S.state_bouts(st))
            if len(strs) >= 3:
                idx = np.sort(rng.choice(len(strs), min(8, len(strs)), replace=False))
                Xs[st] = [S.counts(good, *strs[i])[:, :1200] for i in idx]
        if not Xs:
            continue
        allS = np.concatenate([x.sum(0) for v in Xs.values() for x in v])
        e = np.unique(np.quantile(allS, np.linspace(0, 1, 9)[1:-1]))
        for st, v in Xs.items():
            real = float(np.mean([entropy_measures(x, e)[1] for x in v]))
            shuf = float(np.mean([entropy_measures(x[:, rng.permutation(x.shape[1])], e)[1] for x in v]))
            rows.append(dict(session=S.name, state=st, real=real, shuffled=shuf))
    a = np.array([(r["real"], r["shuffled"]) for r in rows])
    pooled = []
    for f in glob.glob(g5dir + "/*.json"):
        r = json.load(open(f))
        if r["kind"] == "sleep":
            pooled += [v["E0"] for v in r["states"].values()]
    res = dict(rows=rows, n=len(rows), per_stretch_real=float(a[:, 0].mean()), per_stretch_shuffled=float(a[:, 1].mean()),
               fraction_bias=float(a[:, 1].mean() / a[:, 0].mean()),
               rho_real_vs_shuffled=float(spearmanr(a[:, 0], a[:, 1])[0]),
               real_above_shuffled=int((a[:, 0] > a[:, 1]).sum()), pooled_median=float(np.median(pooled)))
    json.dump(res, open(out, "w"), indent=1)
    print({k: v for k, v in res.items() if k != "rows"})


if __name__ == "__main__":
    main(*sys.argv[1:4])
