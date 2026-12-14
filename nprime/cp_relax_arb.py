"""Ball-arithmetic (Arb, 128-bit) check of the relaxation price  I(t;X_t) <= mean_t D(p_t||pi) <= D(p0||pi)
on every 2- and 3-state network with rates in {1/10, 1, 10} (all ordered-pair rates; zero allowed only as a pair),
starts = each vertex, readouts = full state and every 2-block coarse-graining; t uniform on M grid points."""
import itertools, json, sys
from flint import arb, arb_mat, ctx
ctx.prec = 128
G = [arb(1)/10, arb(1), arb(10)]
def xlogx(p):
    return arb(0) if p == 0 else p*p.log()
def run(d, Ts=(arb(1)/2, arb(2), arb(10)), M=12):
    pairs = [(i, j) for i in range(d) for j in range(i+1, d)]
    n = 0; worst1 = None; worst2 = None; fails = 0
    for choice in itertools.product([None] + [(a, b) for a in G for b in G], repeat=len(pairs)):
        Wl = [[arb(0)]*d for _ in range(d)]
        for (i, j), c in zip(pairs, choice):
            if c is not None: Wl[i][j], Wl[j][i] = c
        # irreducible?
        adj = {i: [j for j in range(d) if Wl[i][j] != 0] for i in range(d)}
        seen = {0}; st = [0]
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in seen: seen.add(v); st.append(v)
        if len(seen) < d: continue
        L = arb_mat(d, d)
        for i in range(d):
            for j in range(d):
                if i != j: L[i, j] = Wl[i][j]
            L[i, i] = -sum(Wl[i], arb(0))
        # stationary pi by long-time exp is not exact; use null vector via cofactor (matrix-tree): pi_i ∝ det of minor
        cof = []
        for i in range(d):
            idx = [k for k in range(d) if k != i]
            m = arb_mat(d-1, d-1)
            for a, r in enumerate(idx):
                for b, c in enumerate(idx): m[a, b] = L[r, c]
            cof.append(abs(m.det()))
        Z = sum(cof, arb(0)); pi = [c/Z for c in cof]
        readouts = [[[k] for k in range(d)]]
        if d == 3: readouts += [[[0, 1], [2]], [[0, 2], [1]], [[1, 2], [0]]]
        for T in Ts:
            E = [(L*(T*(arb(2*m+1)/(2*M)))).exp() for m in range(M)]
            for s in range(d):
                rows = [[E[m][s, j] for j in range(d)] for m in range(M)]
                D0 = (arb(1)/pi[s]).log()
                for R in readouts:
                    pr = [[sum((r[k] for k in blk), arb(0)) for blk in R] for r in rows]
                    pib = [sum((pi[k] for k in blk), arb(0)) for blk in R]
                    mix = [sum((pr[m][b] for m in range(M)), arb(0))/M for b in range(len(R))]
                    Hm = -sum((xlogx(x) for x in mix), arb(0))
                    Hr = -sum((xlogx(x) for r in pr for x in r), arb(0))/M
                    I = Hm - Hr
                    meanD = sum((sum((x*(x/q).log() for x, q in zip(r, pib) if x != 0), arb(0)) for r in pr), arb(0))/M
                    ok1 = (meanD - I) > 0 or (meanD - I).contains(0)   # identity gap D(mix||pi) >= 0
                    ok2 = (D0 - meanD) > 0
                    gap = meanD - I
                    # certified: gap lower bound >= -radius and is exactly D(mix||pi)
                    Dmix = sum((x*(x/q).log() for x, q in zip(mix, pib) if x != 0), arb(0))
                    ok1 = (gap - Dmix).contains(0) and Dmix.lower() >= 0
                    n += 1
                    if not (ok1 and ok2): fails += 1
                    sh = float((I/D0).mid())
                    if worst1 is None or sh > worst1: worst1 = sh
    return dict(d=d, cases=n, fails=fails, max_share_I_over_D0=worst1)
if __name__ == "__main__":
    out = [run(2), run(3)]
    print(out); json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "CP_relax_arb.json", "w"))
