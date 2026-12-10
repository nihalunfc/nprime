"""P vs NP study: the emergence twin test on the random 2-SAT transition.

Random 2-SAT with N variables and M = alpha N clauses is satisfiable with high probability for
alpha < 1 and unsatisfiable for alpha > 1, with a scaling window |alpha - 1| ~ N^(-1/3)
(Bollobas, Borgs, Chayes, Kim, Wilson 2001). Twin test (as in the emergence study): compare
alpha = 1 + eps with its twin 1 - eps; the "order" is the probability of being unsatisfiable.
N*(eps) is the size where P_unsat(1+eps) = 4 P_unsat(1-eps). The window law predicts
N* ~ eps^-3, the same exponent 2 beta + gamma = 3 as the giant cluster (mean-field percolation).
Satisfiability is decided exactly in linear time (strongly connected components of the
implication graph).
    python -m nprime.sat_twin -> docs/results/PNP_twin_2sat.json
"""
import json, math, sys, time
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _unsat(N, M, seed):
    np.random.seed(seed)
    V = 2 * N
    src = np.empty(2 * M, np.int64); dst = np.empty(2 * M, np.int64)
    for c in range(M):
        a = np.random.randint(V); b = np.random.randint(V)
        # clause (a or b): not a -> b, not b -> a   (literal x: 2v + sign, negation = x ^ 1)
        src[2 * c] = a ^ 1; dst[2 * c] = b
        src[2 * c + 1] = b ^ 1; dst[2 * c + 1] = a
    # CSR for graph and its transpose
    deg = np.zeros(V + 1, np.int64); rdeg = np.zeros(V + 1, np.int64)
    for e in range(2 * M):
        deg[src[e] + 1] += 1; rdeg[dst[e] + 1] += 1
    for v in range(V):
        deg[v + 1] += deg[v]; rdeg[v + 1] += rdeg[v]
    adj = np.empty(2 * M, np.int64); radj = np.empty(2 * M, np.int64)
    pos = deg[:-1].copy(); rpos = rdeg[:-1].copy()
    for e in range(2 * M):
        adj[pos[src[e]]] = dst[e]; pos[src[e]] += 1
        radj[rpos[dst[e]]] = src[e]; rpos[dst[e]] += 1
    # Kosaraju, iterative
    seen = np.zeros(V, np.bool_); order = np.empty(V, np.int64); no = 0
    stack = np.empty(V, np.int64); it = np.empty(V, np.int64)
    for s in range(V):
        if seen[s]:
            continue
        top = 0; stack[0] = s; it[0] = deg[s]; seen[s] = True
        while top >= 0:
            v = stack[top]
            if it[top] < deg[v + 1]:
                w = adj[it[top]]; it[top] += 1
                if not seen[w]:
                    seen[w] = True; top += 1; stack[top] = w; it[top] = deg[w]
            else:
                order[no] = v; no += 1; top -= 1
    comp = -np.ones(V, np.int64); nc = 0
    for i in range(V - 1, -1, -1):
        s = order[i]
        if comp[s] >= 0:
            continue
        top = 0; stack[0] = s; comp[s] = nc
        while top >= 0:
            v = stack[top]; top -= 1
            for k in range(rdeg[v], rdeg[v + 1]):
                w = radj[k]
                if comp[w] < 0:
                    comp[w] = nc; top += 1; stack[top] = w
        nc += 1
    for v in range(N):
        if comp[2 * v] == comp[2 * v + 1]:
            return 1
    return 0


@njit(parallel=True, cache=True)
def _p_unsat(N, alpha, trials, seed0):
    M = int(round(alpha * N)); out = np.zeros(trials, np.int64)
    for t in prange(trials):
        out[t] = _unsat(N, M, seed0 + t)
    return out.sum()


def p_unsat(N, alpha, trials, seed0=1):
    k = int(_p_unsat(N, alpha, trials, seed0))
    return k / trials, k


def run(eps_list=(0.4, 0.3, 0.2, 0.15, 0.1), Ns=(25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200), trials=2000):
    t0 = time.time(); rows = []
    for e in eps_list:
        for N in Ns:
            pu, ku = p_unsat(N, 1 + e, trials, 7 * N + 1)
            pd, kd = p_unsat(N, 1 - e, trials, 11 * N + 3)
            rows.append(dict(eps=e, N=N, p_above=pu, p_below=pd, ratio=(pu + 0.5 / trials) / (pd + 0.5 / trials)))
            print(rows[-1], flush=True)
    # N* by log-log interpolation of the ratio crossing 4 (see docs/results note: the P_unsat-level reading is the one reported)
    nstar = {}
    for e in eps_list:
        r = [x for x in rows if x["eps"] == e]
        for a, b in zip(r, r[1:]):
            if a["ratio"] < 4 <= b["ratio"]:
                f = (math.log(4) - math.log(a["ratio"])) / (math.log(b["ratio"]) - math.log(a["ratio"]))
                nstar[e] = math.exp(math.log(a["N"]) + f * (math.log(b["N"]) - math.log(a["N"])))
                break
    es = sorted(nstar)
    slope = float(np.polyfit(np.log(es), np.log([nstar[e] for e in es]), 1)[0]) if len(es) >= 3 else None
    return dict(rows=rows, nstar={str(k): v for k, v in nstar.items()}, nu_bar=(-slope if slope is not None else None),
                predicted_nu_bar=3, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    r = run()
    json.dump(r, open("docs/results/PNP_twin_2sat.json", "w"), indent=1)
    print("N*", r["nstar"], "nu_bar", r["nu_bar"])
