"""Independent check (review 2026-12-08) of Sec. "How many levels can N parts support?" in
"When is something emergent?" v2.0: nested (Dyson-type) hierarchical Ising magnets.

Does not import nprime. Own message-passing recursion, validated against brute-force enumeration
on 9- and 16-spin models; then the 228-model grid, the ledger, the budget identity, the
node-budget inequality, the full-hierarchy corollary and the 'ordered cap'.
"""
import math
import itertools
import numpy as np
from scipy.special import logsumexp

LN2 = math.log(2)


def lconv(a, b):
    """log of the convolution of exp(a) and exp(b) (supports step 2, offsets add)."""
    out = np.full(len(a) + len(b) - 1, -np.inf)
    for i in range(len(a)):
        out[i:i + len(b)] = np.logaddexp(out[i:i + len(b)], a[i] + b)
    return out


def lconv_pow(a, k):
    r = a
    for _ in range(k - 1):
        r = lconv(r, a)
    return r


def nested(k, L, J, rho):
    n = [k**l for l in range(L + 1)]
    Jl = [0.0] + [J * rho**(l - 1) for l in range(1, L + 1)]
    M = [np.arange(-n[l], n[l] + 1, 2).astype(float) for l in range(L + 1)]
    u = [np.zeros(2)]
    for l in range(1, L + 1):
        u.append(lconv_pow(u[l - 1], k) + Jl[l] * M[l]**2 / (2 * n[l]))
    o = [None] * (L + 1)
    o[L] = np.zeros(n[L] + 1)
    for l in range(L - 1, -1, -1):
        sib = lconv_pow(u[l], k - 1) if k > 1 else np.zeros(1)
        par = Jl[l + 1] * M[l + 1]**2 / (2 * n[l + 1]) + o[l + 1]
        # parent value index j = own index i + sibling index s
        o[l] = np.array([logsumexp(sib + par[i:i + len(sib)]) for i in range(n[l] + 1)])
    P = [u[l] + o[l] - logsumexp(u[l] + o[l]) for l in range(L + 1)]
    E2 = [float(np.exp(P[l]) @ M[l]**2) for l in range(L + 1)]
    lnZ = float(logsumexp(u[L]))
    nodes = [k**(L - l) for l in range(L + 1)]
    H = lnZ - sum(nodes[l] * Jl[l] * E2[l] / (2 * n[l]) for l in range(1, L + 1))
    TC = n[L] * LN2 - H
    C, TCB = [], [0.0]
    for l in range(1, L + 1):
        null = lconv_pow(P[l - 1], k)
        null -= logsumexp(null)
        p = np.exp(P[l])
        C.append(float(p @ (P[l] - null)))
        internal = sum(k**(l - j) * Jl[j] * E2[j] / (2 * n[j]) for j in range(1, l + 1))
        HB = float(logsumexp(u[l] + o[l])) - internal - float(p @ o[l])
        TCB.append(n[l] * LN2 - HB)
    b = [TCB[l] - k * TCB[l - 1] for l in range(1, L + 1)]
    m = [math.sqrt(E2[l]) / n[l] for l in range(1, L + 1)]
    return dict(TC=TC, C=C, b=b, m=m, nodes=nodes[1:], P=P)


def brute(k, L, J, rho):
    N = k**L
    s = ((np.arange(1 << N)[:, None] >> np.arange(N)) & 1) * 2 - 1
    lw = np.zeros(len(s))
    blocksums = {}
    for l in range(1, L + 1):
        nl = k**l
        sums = s.reshape(len(s), -1, nl).sum(2)
        blocksums[l] = sums
        lw += J * rho**(l - 1) * (sums**2).sum(1) / (2 * nl)
    lw -= logsumexp(lw)
    p = np.exp(lw)
    H = -float(p @ lw)
    TC = N * LN2 - H
    C = []
    marg = {0: np.array([0.5, 0.5])}
    for l in range(1, L + 1):
        nl = k**l
        vals = np.arange(-nl, nl + 1, 2)
        pm = np.array([p[blocksums[l][:, 0] == v].sum() for v in vals])
        marg[l] = pm
        null = marg[l - 1]
        for _ in range(k - 1):
            null = np.convolve(null, marg[l - 1])
        ok = pm > 0
        C.append(float(pm[ok] @ np.log(pm[ok] / null[ok])))
    # TC of the first block at each level from the exact joint of its spins
    TCB = [0.0]
    for l in range(1, L + 1):
        nl = k**l
        idx = np.arange(1 << N) & ((1 << nl) - 1)
        pb = np.bincount(idx, weights=p, minlength=1 << nl)
        pb = pb[pb > 0]
        TCB.append(nl * LN2 + float(pb @ np.log(pb)))
    b = [TCB[l] - k * TCB[l - 1] for l in range(1, L + 1)]
    return dict(TC=TC, C=C, b=b)


print("== recursion vs brute force ==")
for k, L, J, rho in [(2, 4, 0.8, 0.7), (4, 2, 1.1, 0.9), (3, 2, 0.6, 0.5), (2, 4, 1.6, 0.9)]:
    a, bb = nested(k, L, J, rho), brute(k, L, J, rho)
    err = max(abs(a["TC"] - bb["TC"]), max(abs(x - y) for x, y in zip(a["C"], bb["C"])), max(abs(x - y) for x, y in zip(a["b"], bb["b"])))
    print("  k=%d L=%d J=%.1f rho=%.1f  TC=%.6f  C=%s  b=%s  max diff %.1e" % (k, L, J, rho, a["TC"], np.round(a["C"], 4).tolist(), np.round(a["b"], 4).tolist(), err))

print("== paper example k=4, L=6, J=0.3, rho=0.9 ==")
r = nested(4, 6, 0.3, 0.9)
print("  C by level:", np.round(r["C"], 3).tolist(), " b:", np.round(r["b"], 3).tolist())

print("== 228-model grid ==")
rows = []
for k, L in [(2, 12), (3, 7), (4, 6), (8, 4)]:
    for rho in (0.5, 0.7, 0.9):
        for J in np.linspace(0.2, 2.0, 19):
            r = nested(k, L, float(J), rho)
            r.update(k=k, L=L, J=float(J), rho=rho, N=k**L)
            rows.append(r)
print("  models:", len(rows))
led = max(sum(nn * c for nn, c in zip(r["nodes"], r["C"])) - r["TC"] for r in rows)
chain = max(abs(sum(nn * bb for nn, bb in zip(r["nodes"], r["b"])) - r["TC"]) / max(1, r["TC"]) for r in rows)
node = max(max(c - bb for c, bb in zip(r["C"], r["b"])) for r in rows)
print("  max(ledger - TC) = %.2e   max rel |sum b - TC| = %.2e   max (C_v - b_v) = %.2e" % (led, chain, node))
full = [r for r in rows if all(c >= 1 for c in r["C"])]
viol = [r for r in full if r["k"] < 1 + (r["N"] - 1) / r["TC"] - 1e-12]
viol2 = [r for r in full if r["k"] < 1 + r["N"] / r["TC"] - 1e-12]
print("  full hierarchies: %d; violating k >= 1+(N-1)/TC: %d; violating k >= 1+N/TC: %d" % (len(full), len(viol), len(viol2)))
used = max(sum(nn * c for nn, c in zip(r["nodes"], r["C"])) / r["TC"] for r in rows)
print("  largest ledger share: %.4f" % used)
# ordered cap: children macros are NOT two-valued (n_l + 1 values); how far above (k-1) ln 2 does C go?
exc = []
for r in rows:
    for l in range(1, r["L"] + 1):
        mchild = 1.0 if l == 1 else r["m"][l - 2]
        if mchild >= 0.9:
            exc.append((r["C"][l - 1] - (r["k"] - 1) * LN2, r["k"], r["J"], r["rho"], l, mchild))
exc.sort(reverse=True)
print("  ordered children (m>=0.9): max C - (k-1)ln2 = %.4f at k=%d J=%.1f rho=%.1f level %d (child m=%.3f)" % exc[0])
k2 = [max(r["C"]) for r in rows if r["k"] == 2]
print("  k=2: largest C at any node over the grid = %.4f (one nat needs 1)" % max(k2))
k2any = max((c, r["J"], r["rho"], l + 1) for r in rows if r["k"] == 2 for l, c in enumerate(r["C"]))
print("  k=2 largest node:", k2any)
