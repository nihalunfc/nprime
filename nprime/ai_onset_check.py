"""Independent double-check for study AI1.

1. Recomputes C for every BIG-bench 3-shot cell with separate code (law of K by
   direct enumeration of part patterns instead of the Poisson-binomial recursion,
   independent shuffle floor) and compares with the stored table.
2. Recomputes the copy shares from the raw logs with a different parser.
3. Reruns chosen own-model runs from scratch and compares every stored number.

python -m nprime.ai_onset_check --bblogs DIR --bb DIR --runs DIR --out FILE
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os

import numpy as np


def law_K_enum(q):
    L = len(q)
    p = np.zeros(L + 1)
    for pat in itertools.product((0, 1), repeat=L):
        w = 1.0
        for b, qi in zip(pat, q):
            w *= qi if b else 1 - qi
        p[sum(pat)] += w
    return p


def C_indep(z, rng, nshuf=20):
    def raw(zz):
        n, L = zz.shape
        pk = np.array([np.mean(zz.sum(1) == k) for k in range(L + 1)])
        pn = law_K_enum(zz.mean(0))
        return sum(a * math.log(a / b) for a, b in zip(pk, pn) if a > 0)
    fl = []
    for _ in range(nshuf):
        zs = np.column_stack([rng.permutation(z[:, j]) for j in range(z.shape[1])])
        fl.append(raw(zs))
    return raw(z) - float(np.mean(fl))


def parts(out, tgt, L):
    o = out.strip().rjust(L, "\0")[-L:] if len(out.strip()) <= L else out.strip()[-L:]
    t = tgt.strip().rjust(L, "\0")
    # an output longer than L has extra leading characters; position L-1.. only
    return np.array([o[k] == t[k] for k in range(L)], dtype=np.int8)[::-1]


def check_bigbench(logdir, bbdir, rng):
    from nprime.ai_onset import BIGG_SIZES
    table = json.load(open(os.path.join(bbdir, "bigbench_T0.json")))
    stored = {(e["subtask"], r["size"]): (r["C"], r["em"]) for e in table if e["shots"] == 3 for r in e["rows"]}
    Ls = {e["subtask"]: e["L"] for e in table if e["shots"] == 3}
    diffs, emdiffs = [], []
    first = {}
    for size in BIGG_SIZES:
        d = json.load(open(os.path.join(logdir, f"full-log_BIG-G_{size}_T=0.json")))
        nf = nt = 0
        for q in d["queries"]:
            if q["function"] != "generate_text" or q["shots"] != 3:
                continue
            L = Ls[q["task"]]
            items = [(s["output"], next(iter(s["targets"]))) for s in q["samples"]]
            z = np.array([parts(o, t, L) for o, t in items])
            c = C_indep(z, rng)
            em = float(np.mean([o.strip() == t.strip() for o, t in items]))
            sc, se = stored[(q["task"], size)]
            diffs.append(abs(c - sc))
            emdiffs.append(abs(em - se))
            for s in q["samples"]:
                block = s["input"][s["input"].rfind("Q:"):]
                choices = [ln.split("choice:", 1)[1].strip() for ln in block.splitlines() if "choice:" in ln]
                nt += 1
                nf += bool(choices) and s["output"].strip() == choices[0]
        first[size] = nf / nt
    return dict(n_cells=len(diffs), max_abs_C_diff=float(max(diffs)), median_abs_C_diff=float(np.median(diffs)),
                max_abs_em_diff=float(max(emdiffs)), first_choice_share=first)


def check_runs(rundir, jobs, tmp):
    from nprime.ai_onset import _job
    out = []
    for fam, d, seed in jobs:
        _job((fam, d, seed, tmp))
        a = json.load(open(os.path.join(rundir, f"{fam}_d{d}_s{seed}.json")))
        b = json.load(open(os.path.join(tmp, f"{fam}_d{d}_s{seed}.json")))
        dm = max(abs(x["tf"]["em"] - y["tf"]["em"]) for x, y in zip(a["hist"], b["hist"]))
        dc = max(abs(x["tf"]["C"] - y["tf"]["C"]) for x, y in zip(a["hist"], b["hist"]))
        out.append(dict(run=f"{fam}_d{d}_s{seed}", n_evals=len(a["hist"]), max_em_diff=dm, max_C_diff=dc))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bblogs", required=True)
    ap.add_argument("--bb", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", default="ind:64:1,add:32:0,sel:64:2")
    a = ap.parse_args()
    rng = np.random.default_rng(12345)
    res = dict(bigbench=check_bigbench(a.bblogs, a.bb, rng))
    jobs = [(j.split(":")[0], int(j.split(":")[1]), int(j.split(":")[2])) for j in a.jobs.split(",")]
    tmp = a.out + ".reruns"
    os.makedirs(tmp, exist_ok=True)
    res["reruns"] = check_runs(a.runs, jobs, tmp)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
