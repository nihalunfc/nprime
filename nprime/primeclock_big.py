"""Study Q1f: the prime clock (and the whole-history gap histogram) far past 10^13.

The whole-history statistic N_T/pi(N) of the flagship paper needs the exact histogram of every gap
between consecutive primes up to N. The Numba pass in ``primeclock.whole_history`` does about 1.4e9
integers a second on 4 cores (10^14 in ~20 h). This module drives a small C program
(``nprime/csrc/gaphist.c``: mod-30 wheel, pre-sieved pattern, L2-sized blocks), about 5x faster,
over independent chunks [a, b) that are saved one file each, so a run can stop and resume anywhere.

    python -m nprime.primeclock_big run --upto 1e14 --work DIR      # chunks (resumable)
    python -m nprime.primeclock_big combine --work DIR --out FILE   # rows at every checkpoint

Rows use ``primeclock.summarise`` unchanged, so they are directly comparable with Q1b/Q1e.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "csrc", "gaphist.c")


def build(dest=None) -> str:
    """Compile gaphist.c (once per source version) and return the binary path."""
    import hashlib
    h = hashlib.sha1(open(SRC, "rb").read()).hexdigest()[:10]
    dest = dest or os.path.join(os.path.expanduser("~"), ".cache", "nprime")
    os.makedirs(dest, exist_ok=True)
    exe = os.path.join(dest, f"gaphist-{h}")
    if not os.path.exists(exe):
        cc = os.environ.get("CC", "cc")
        subprocess.check_call([cc, "-O3", "-march=native", "-o", exe, SRC, "-lm"])
    return exe


def chunk(exe: str, a: int, b: int) -> dict:
    """Primes p with a <= p < b: count, first, last and the histogram of gaps inside [a, b)."""
    out = subprocess.run([exe, str(a), str(b)], check=True, capture_output=True, text=True).stdout.split("\n")
    count, first, last = int(out[0]), int(out[1]), int(out[2])
    hist = {}
    for line in out[3:]:
        if line.strip():
            g, n = line.split()
            hist[int(g)] = int(n)
    return dict(a=a, b=b, count=count, first=first, last=last, hist=hist)


def run(upto: float, work: str, step: float = 1e11, procs: int = 4, deadline: float | None = None, log=print) -> int:
    """Compute every missing chunk [k*step, (k+1)*step) below upto; returns the number still missing.
    deadline = seconds after which no new chunk is started (for runs split into short sessions)."""
    exe = build()
    N, S = int(upto), int(step)
    cdir = os.path.join(work, "chunks")
    os.makedirs(cdir, exist_ok=True)
    todo = [k for k in range(N // S) if not os.path.exists(os.path.join(cdir, f"{k:06d}.json"))]
    t0 = time.time()
    done = [0]

    def one(k):
        if deadline is not None and time.time() - t0 > deadline:
            return False
        r = chunk(exe, k * S, (k + 1) * S)
        tmp = os.path.join(cdir, f"{k:06d}.json.tmp")
        with open(tmp, "w") as f:
            json.dump(r, f)
        os.replace(tmp, os.path.join(cdir, f"{k:06d}.json"))
        done[0] += 1
        if done[0] % 20 == 0:
            log(f"  {done[0]}/{len(todo)} chunks, {time.time() - t0:.0f} s")
        return True

    with ThreadPoolExecutor(procs) as ex:
        res = list(ex.map(one, todo))
    missing = sum(1 for r in res if not r)
    log(f"chunks done {sum(res)}, still missing {missing}, {time.time() - t0:.0f} s")
    return missing


def combine(work: str, step: float = 1e11, every: float = 1e12, upto: float | None = None, log=print) -> list:
    """Join the chunks in order and summarise at every multiple of `every` (rows as in primeclock.summarise)."""
    from .primeclock import summarise, GH
    S, E = int(step), int(every)
    cdir = os.path.join(work, "chunks")
    files = sorted(f for f in os.listdir(cdir) if f.endswith(".json"))
    hist = np.zeros(GH, np.int64)
    hist[1] += 1; hist[2] += 2          # 2->3, 3->5, 5->7 (7 is the first prime of chunk 0)
    npr, last = 3, 5
    rows = []
    for i, fn in enumerate(files):
        k = int(fn[:6])
        if k != i:
            break                        # stop at the first missing chunk
        r = json.load(open(os.path.join(cdir, fn)))
        assert r["a"] == k * S and r["b"] == (k + 1) * S
        if r["count"]:
            hist[r["first"] - last] += 1
            for g, n in r["hist"].items():
                hist[int(g)] += n
            npr += r["count"]
            last = r["last"]
        x = (k + 1) * S
        if x % E == 0 and (upto is None or x <= upto):
            row = summarise(hist.copy(), x, npr, last)
            rows.append(row)
            log(f"  N={x:.3e}  pi={npr:,}  N_T/pi={row['NT_over_pi']:.6f}  maxgap={row['maxgap']}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m nprime.primeclock_big")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--upto", type=float, required=True); r.add_argument("--work", required=True)
    r.add_argument("--step", type=float, default=1e11); r.add_argument("--procs", type=int, default=4)
    r.add_argument("--deadline", type=float, default=None)
    c = sub.add_parser("combine"); c.add_argument("--work", required=True); c.add_argument("--out", required=True)
    c.add_argument("--step", type=float, default=1e11); c.add_argument("--every", type=float, default=1e12)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        sys.exit(1 if run(a.upto, a.work, a.step, a.procs, a.deadline) else 0)
    rows = combine(a.work, a.step, a.every)
    with open(a.out, "w") as f:
        json.dump(dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), step=a.step, rows=rows), f)


if __name__ == "__main__":
    main()
