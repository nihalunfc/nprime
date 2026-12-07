"""Learning onset in deep sparse networks (study S1).

Side result of phase 7 (X8 in prime_uses.py): a deep network whose every layer is wired by
one sparse graph stays at chance until the depth reaches the graph distance from the input
neurons to the read-out neurons, then jumps to ~97% in one layer.

This module asks what sets that onset, how sharp it is, and where it stops working.

  O1  replicate X8 with every depth 1..12 and several seeds
  O2  light-cone law: onset depth L* = d_min(inputs, read-out), exact for zero-bias nets
  O3  sparsity and size: random k-regular graphs, n = 500..20,000, k = 3..16; LPS prime graphs
  O4  what sets the jump height: read-out coverage of the input field (feature-specific tasks)
  O5  upper edge: depth window [L*, L_max] vs init gain (ordered / chaotic phase), tanh vs ReLU
  O6  layered sparse MLP: a fresh random graph per layer (X-Net / RadiX style) vs one tied graph
  O7  datasets: digits 8x8, a random-teacher task, a single-pixel task, a two-pixel XOR task

Everything is numpy + scipy.sparse, seeded, and regenerates in minutes.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from numba import njit, prange
from scipy.sparse.csgraph import shortest_path

from .prime_uses import lps_graph, random_regular, ring_lattice, scale_free

# --------------------------------------------------------------------------- graphs


def torus_grid(side):
    """2D periodic square lattice (degree 4)."""
    n = side * side
    idx = np.arange(n).reshape(side, side)
    r = np.concatenate([idx.ravel(), idx.ravel()])
    c = np.concatenate([np.roll(idx, 1, 0).ravel(), np.roll(idx, 1, 1).ravel()])
    A = sp.coo_matrix((np.ones(r.size), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    return A.tocsr()


def erdos_renyi(n, mean_deg, seed=0):
    rng = np.random.default_rng(seed)
    m = int(n * mean_deg / 2)
    r = rng.integers(0, n, m)
    c = rng.integers(0, n, m)
    keep = r != c
    A = sp.coo_matrix((np.ones(keep.sum()), (r[keep], c[keep])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    return A.tocsr()


def distances_from(A, src):
    D = shortest_path(A, unweighted=True, indices=src, directed=False)
    D = np.atleast_2d(D)
    return D


def set_distance(A, src):
    """Distance of every node to the nearest source node."""
    D = distances_from(A, src).min(axis=0)
    D[~np.isfinite(D)] = 1e9
    return D


# --------------------------------------------------------------------------- kernels


@njit(parallel=True, cache=True)
def _spmm(ip, ix, w, H):
    n, B = ip.size - 1, H.shape[1]
    out = np.zeros((n, B))
    for i in prange(n):
        for e in range(ip[i], ip[i + 1]):
            we, j = w[e], ix[e]
            for b in range(B):
                out[i, b] += we * H[j, b]
    return out


@njit(parallel=True, cache=True)
def _spmm_t(cp, tp, rows, w, D):
    n, B = cp.size - 1, D.shape[1]
    out = np.zeros((n, B))
    for j in prange(n):
        for k in range(cp[j], cp[j + 1]):
            e = tp[k]
            we, i = w[e], rows[e]
            for b in range(B):
                out[j, b] += we * D[i, b]
    return out


@njit(parallel=True, cache=True)
def _wgrad(rows, ix, dz, h):
    E, B = rows.size, dz.shape[1]
    g = np.zeros(E)
    for e in prange(E):
        i, j = rows[e], ix[e]
        s = 0.0
        for b in range(B):
            s += dz[i, b] * h[j, b]
        g[e] = s
    return g


# --------------------------------------------------------------------------- network


class SparseNet:
    """h_0 = x placed on the input nodes (zeros elsewhere); h_{l+1} = phi(W_l h_l + b_l) where W_l
    has the sparsity pattern of graph A_l plus self loops; linear soft-max read-out on a fixed set
    of nodes. Trained with Adam on cross-entropy. Shapes are (nodes, batch)."""

    def __init__(self, graphs, inp, out, n_cls, gain=1.5, act="tanh", bias=False, seed=0):
        rng = np.random.default_rng(seed)
        self.n = graphs[0].shape[0]
        self.inp, self.out = np.asarray(inp), np.asarray(out)
        self.act, self.bias = act, bias
        self.pat = []
        self.W = []
        for A in graphs:
            S = (sp.csr_matrix(A) + sp.identity(self.n, format="csr"))
            S = (S > 0).astype(np.float64).tocsr()
            S.sort_indices()
            rows = np.repeat(np.arange(self.n), np.diff(S.indptr))
            deg = np.diff(S.indptr).astype(float)
            tp = np.argsort(S.indices, kind="stable")
            cp = np.concatenate([[0], np.cumsum(np.bincount(S.indices, minlength=self.n))])
            self.pat.append((S.indptr.astype(np.int64), S.indices.astype(np.int64), rows.astype(np.int64),
                             cp.astype(np.int64), tp.astype(np.int64)))
            self.W.append(rng.standard_normal(S.nnz) * gain / np.sqrt(deg[rows]))
        self.b = [np.zeros(self.n) for _ in graphs]
        self.V = rng.standard_normal((n_cls, self.out.size)) * 0.1
        self.c = np.zeros(n_cls)

    def _phi(self, z):
        return np.tanh(z) if self.act == "tanh" else np.maximum(z, 0.0)

    def _dphi(self, z, h):
        return (1.0 - h * h) if self.act == "tanh" else (z > 0).astype(z.dtype)

    def forward(self, X):
        h = np.zeros((self.n, X.shape[0]))
        h[self.inp] = X.T
        hs, zs = [h], []
        for L in range(len(self.W)):
            z = _spmm(self.pat[L][0], self.pat[L][1], self.W[L], h)
            if self.bias:
                z += self.b[L][:, None]
            h = self._phi(z)
            zs.append(z)
            hs.append(h)
        logits = self.V @ hs[-1][self.out] + self.c[:, None]
        return hs, zs, logits

    def params(self):
        p = self.W + [self.V, self.c]
        return p + self.b if self.bias else p

    def grads(self, X, y):
        hs, zs, lg = self.forward(X)
        B = X.shape[0]
        pr = np.exp(lg - lg.max(0, keepdims=True))
        pr /= pr.sum(0, keepdims=True)
        loss = -np.mean(np.log(pr[y, np.arange(B)] + 1e-12))
        g = pr
        g[y, np.arange(B)] -= 1.0
        g /= B
        gV = g @ hs[-1][self.out].T
        gc = g.sum(1)
        dh = np.zeros_like(hs[-1])
        dh[self.out] = self.V.T @ g
        gW = [None] * len(self.W)
        gb = [None] * len(self.W)
        for L in range(len(self.W) - 1, -1, -1):
            dz = dh * self._dphi(zs[L], hs[L + 1])
            ip, ix, rows, cp, tp = self.pat[L]
            dz = np.ascontiguousarray(dz)
            gW[L] = _wgrad(rows, ix, dz, hs[L])
            gb[L] = dz.sum(1)
            if L:
                dh = _spmm_t(cp, tp, rows, self.W[L], dz)
        out = gW + [gV, gc]
        return (out + gb if self.bias else out), loss

    def fit(self, X, y, epochs=30, lr=0.01, batch=64, seed=0):
        rng = np.random.default_rng(seed + 1)
        P = self.params()
        m1 = [np.zeros_like(p) for p in P]
        m2 = [np.zeros_like(p) for p in P]
        t = 0
        for _ in range(epochs):
            perm = rng.permutation(X.shape[0])
            for i in range(0, X.shape[0], batch):
                b = perm[i:i + batch]
                G, _ = self.grads(X[b], y[b])
                t += 1
                for j, (p, g) in enumerate(zip(P, G)):
                    m1[j] = 0.9 * m1[j] + 0.1 * g
                    m2[j] = 0.999 * m2[j] + 0.001 * g * g
                    p -= lr * (m1[j] / (1 - 0.9 ** t)) / (np.sqrt(m2[j] / (1 - 0.999 ** t)) + 1e-8)
        return self

    def accuracy(self, X, y):
        _, _, lg = self.forward(X)
        return float(np.mean(lg.argmax(0) == y))


# --------------------------------------------------------------------------- tasks


def task(name, seed=0):
    """Returns X_train, y_train, X_test, y_test, n_inputs, n_classes, chance (majority share in test)."""
    rng = np.random.default_rng(seed)
    if name == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        X, y = d.data / 16.0, d.target
        p = np.random.default_rng(0).permutation(len(y))
        tr, te = p[:1300], p[1300:]
    elif name == "cancer":
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer()
        X = (d.data - d.data.mean(0)) / d.data.std(0)
        X = np.tanh(X / 2)
        y = d.target
        p = np.random.default_rng(0).permutation(len(y))
        tr, te = p[:400], p[400:]
    else:
        m = 3000
        X = rng.standard_normal((m, 64))
        if name == "teacher":            # every input matters
            w = rng.standard_normal(64)
            y = (X @ w > 0).astype(int)
        elif name.startswith("pixel"):   # pixel<j>: only input j matters
            j = int(name[5:])
            y = (X[:, j] > 0).astype(int)
        elif name.startswith("xor"):     # xor<i>_<j>: only the product of inputs i, j matters
            i, j = map(int, name[3:].split("_"))
            y = (X[:, i] * X[:, j] > 0).astype(int)
        else:
            raise ValueError(name)
        X = np.tanh(X)
        tr, te = np.arange(2000), np.arange(2000, m)
    yt = y[te]
    chance = float(np.bincount(yt).max() / yt.size)
    return X[tr], y[tr], X[te], yt, X.shape[1], int(y.max() + 1), chance


# --------------------------------------------------------------------------- geometry


def readout_set(A, inp, k=64, mode="far", seed=0, band=None):
    """far = the k nodes farthest from the inputs (X8); random = k random non-input nodes;
    band = k nodes at exactly distance `band` from the inputs."""
    D = set_distance(A, inp)
    rng = np.random.default_rng(seed + 7)
    if mode == "far":
        return np.argsort(-D, kind="stable")[:k]
    cand = np.setdiff1d(np.arange(A.shape[0]), inp)
    if mode == "band":
        cand = cand[D[cand] == band]
    return np.sort(rng.choice(cand, size=min(k, cand.size), replace=False))


def cone_stats(A, inp, out, depths):
    """Light-cone geometry, computed before any training.
    d_min: depth at which the first read-out node can see any input.
    cover(L): share of inputs inside the union of read-out cones at depth L.
    best(L): share of inputs seen by the single best read-out node.
    reach(L): share of read-out nodes that see at least one input."""
    D = distances_from(A, inp)[:, out]          # (n_inp, n_out)
    D[~np.isfinite(D)] = 1e9
    res = dict(d_min=float(D.min()), d_med=float(np.median(D.min(0))), cover={}, best={}, reach={})
    for L in depths:
        seen = D <= L
        res["cover"][L] = float(seen.any(1).mean())
        res["best"][L] = float(seen.sum(0).max() / D.shape[0])
        res["reach"][L] = float(seen.any(0).mean())
    return res


def predict_onset(n, k, s=64, m=64):
    """Closed-form onset depth for s scattered inputs on a random k-regular graph of n nodes, read-out =
    the m nodes farthest from the inputs. The cone of the inputs after d layers holds about
    |B_d| = s (1 + k ((k-1)^d - 1) / (k-2)) nodes if no overlaps (tree-like growth); with random overlaps a
    node is still outside with probability exp(-|B_d| / n). The far read-out set is first touched at the
    smallest d where fewer than m nodes remain outside."""
    d = 0
    while True:
        ball = s * (1 + k * ((k - 1) ** d - 1) / (k - 2))
        if n * math.exp(-ball / n) < m:
            return d
        d += 1


def layered_reach(graphs, inp, out):
    """For per-layer graphs: first depth at which any read-out node is reachable."""
    n = graphs[0].shape[0]
    alive = np.zeros(n, bool)
    alive[inp] = True
    for L, A in enumerate(graphs, 1):
        alive = alive | (sp.csr_matrix(A) @ alive.astype(float) > 0)
        if alive[out].any():
            return L
    return None


QUICK = dict(on=False)


def run(graph, L, tk, out=None, inp=None, gain=1.5, act="tanh", bias=False, seed=0, epochs=None,
        per_layer=None):
    Xtr, ytr, Xte, yte, nin, ncls, chance = tk
    inp = np.arange(nin) if inp is None else inp
    graphs = per_layer[:L] if per_layer is not None else [graph] * L
    ep = epochs or (30 if Xtr.shape[0] < 1500 else 20)
    if QUICK["on"]:
        ep = 3
    net = SparseNet(graphs, inp, out, ncls, gain=gain, act=act, bias=bias, seed=seed).fit(Xtr, ytr, epochs=ep, seed=seed)
    return net.accuracy(Xte, yte)


def onset_depth(accs, chance, margin=0.05):
    for L in sorted(accs):
        if accs[L] > chance + margin:
            return L
    return None


def relabel(A, seed):
    """Same graph, node labels shuffled (so nodes 0..63 become a scattered set)."""
    p = np.random.default_rng(seed).permutation(A.shape[0])
    P = sp.csr_matrix((np.ones(p.size), (np.arange(p.size), p)), shape=A.shape)
    return (P @ A @ P.T).tocsr()


def bfs_ball_inputs(A, k, root=0):
    D = set_distance(A, np.array([root]))
    return np.sort(np.argsort(D, kind="stable")[:k])


def probe_accuracy(tk, cols):
    """Prediction without the deep net: logistic regression on the covered inputs only."""
    from sklearn.linear_model import LogisticRegression
    Xtr, ytr, Xte, yte, _, _, chance = tk
    if len(cols) == 0:
        return chance
    m = LogisticRegression(max_iter=2000).fit(Xtr[:, cols], ytr)
    return float(m.score(Xte[:, cols], yte))


def mean_field_depth(gain, act="tanh", iters=400):
    """Mean-field signal propagation (Poole et al. 2016; Schoenholz et al. 2017) for weights of
    variance gain^2/fan-in, no bias: fixed-point length q*, slope chi_1 and the correlation depth
    scale xi_c = -1/ln(chi_c) (chaotic side) used as a reference for the trainable depth window."""
    z, wq = np.polynomial.hermite_e.hermegauss(80)
    wq = wq / wq.sum()
    phi = np.tanh if act == "tanh" else (lambda u: np.maximum(u, 0))
    dphi = (lambda u: 1 - np.tanh(u) ** 2) if act == "tanh" else (lambda u: (u > 0).astype(float))
    q = 1.0
    for _ in range(iters):
        q = gain ** 2 * np.sum(wq * phi(np.sqrt(q) * z) ** 2)
        if q < 1e-12:
            break
    chi = gain ** 2 * np.sum(wq * dphi(np.sqrt(max(q, 1e-12)) * z) ** 2)
    xi = float("inf") if abs(math.log(chi)) < 1e-9 else -1.0 / math.log(chi) if chi < 1 else 1.0 / math.log(chi)
    return dict(q_star=float(q), chi1=float(chi), xi=float(xi))


# --------------------------------------------------------------------------- experiments


def o1_replicate(quick=False):
    tk = task("digits")
    A, _ = lps_graph(5, 13)
    n = A.shape[0]
    nets = [("LPS prime graph X^(5,13)", A), ("random 6-regular", random_regular(n, 6, 1)),
            ("small-world (ring, 10% rewired)", ring_lattice(n, 6, 0.1, 2)),
            ("ring lattice", ring_lattice(n, 6, 0.0))]
    seeds = (0,) if quick else (0, 1, 2)
    res = {}
    inp = np.arange(64)
    for name, G in nets:
        out = readout_set(G, inp)
        cs = cone_stats(G, inp, out, range(1, 13))
        dm = int(cs["d_min"])
        depths = list(range(1, min(dm + 3, 11))) if dm < 50 else []
        if quick:
            depths = [d for d in depths if abs(d - dm) <= 1]
        acc = {L: [run(G, L, tk, out, seed=s) for s in seeds] for L in depths}
        res[name] = dict(d_min=dm, d_med=cs["d_med"], acc={str(L): v for L, v in acc.items()},
                         onset=onset_depth({L: np.mean(v) for L, v in acc.items()}, tk[6]),
                         reach={str(k): v for k, v in cs["reach"].items()}, cover={str(k): v for k, v in cs["cover"].items()})
        print(f"  O1 {name}: d_min={dm} onset={res[name]['onset']} " +
              " ".join(f"L{L}={np.mean(v):.3f}" for L, v in acc.items()), flush=True)
    # same wiring, inputs placed differently: is the prime/random gap about the graph or the input placement?
    swap = {}
    for name, G in nets[:2]:
        for place, Gp, ip in (("BFS ball (nodes 0-63 of BFS order)", G, bfs_ball_inputs(G, 64)),
                              ("scattered (random labels)", relabel(G, 3), inp)):
            out = readout_set(Gp, ip)
            cs = cone_stats(Gp, ip, out, [1])
            dm = int(cs["d_min"])
            acc = {L: run(Gp, L, tk, out, inp=ip) for L in (dm - 1, dm)}
            swap[f"{name} | {place}"] = dict(d_min=dm, acc={str(k): v for k, v in acc.items()})
            print(f"  O1b {name} | {place}: d_min={dm} " + " ".join(f"L{k}={v:.3f}" for k, v in acc.items()), flush=True)
    # bias does not move the onset
    G = nets[1][1]
    out = readout_set(G, inp)
    b = {L: run(G, L, tk, out, bias=True) for L in (2, 3)}
    print(f"  O1c bias=True: " + " ".join(f"L{k}={v:.3f}" for k, v in b.items()), flush=True)
    return dict(rows=res, placement=swap, bias={str(k): v for k, v in b.items()}, chance=tk[6], nodes=int(n))


def o3_size_degree(quick=False):
    tk = task("digits")
    inp = np.arange(64)
    sizes = (512, 2048, 8192) if not quick else (512,)
    degs = (4, 6, 10, 16) if not quick else (6,)
    rows = []
    for n in sizes:
        for k in degs:
            G = random_regular(n, k, 11)
            out = readout_set(G, inp)
            dm = int(cone_stats(G, inp, out, [1])["d_min"])
            pred = math.log((n - 64) / 64.0) / math.log(k - 1) if k > 2 else None
            acc = {L: run(G, L, tk, out, epochs=20) for L in (dm - 1, dm, dm + 1) if L >= 1}
            on = onset_depth(acc, tk[6])
            rows.append(dict(graph="random", n=n, k=k, d_min=dm, pred=pred, onset=on, acc={str(a): b for a, b in acc.items()}))
            print(f"  O3 n={n} k={k}: d_min={dm} (log-pred {pred:.2f}) onset={on} " +
                  " ".join(f"L{a}={b:.3f}" for a, b in acc.items()), flush=True)
    for p, q in ((5, 13), (5, 17), (13, 17), (5, 29))[: (4 if not quick else 1)]:
        A, info = lps_graph(p, q)
        A = relabel(A, 3)
        out = readout_set(A, inp)
        dm = int(cone_stats(A, inp, out, [1])["d_min"])
        n, k = info["n"], info["degree"]
        acc = {L: run(A, L, tk, out, epochs=20) for L in (dm - 1, dm) if L >= 1} if n < 6000 else {}
        rows.append(dict(graph=f"LPS X^({p},{q})", n=n, k=k, d_min=dm, pred=math.log((n - 64) / 64.0) / math.log(k - 1),
                         onset=onset_depth(acc, tk[6]) if acc else None, acc={str(a): b for a, b in acc.items()}))
        print(f"  O3 LPS({p},{q}) n={n} k={k}: d_min={dm} " + " ".join(f"L{a}={b:.3f}" for a, b in acc.items()), flush=True)
    return dict(rows=rows, chance=tk[6])


def o4_coverage(quick=False):
    """Graded onset on lattices and with nearby read-outs; prediction from covered inputs alone."""
    tk = task("digits")
    n = 2184
    out = {}
    cases = []
    R = ring_lattice(n, 6, 0.0)
    cases.append(("ring lattice, read-out next to inputs", R, np.arange(64), np.arange(64, 128), (1, 2, 4, 6, 8, 11, 14)))
    side = 48
    T = torus_grid(side)
    idx = np.arange(side * side).reshape(side, side)
    cases.append(("2D grid, read-out next to inputs", T, idx[:8, :8].ravel(), idx[:8, 8:16].ravel(), (1, 2, 3, 4, 6, 8, 10)))
    G = random_regular(n, 6, 1)
    cases.append(("random 6-regular, random read-out", G, np.arange(64), readout_set(G, np.arange(64), mode="random"), (1, 2, 3, 4)))
    S = ring_lattice(n, 6, 0.1, 2)
    cases.append(("small-world, random read-out", S, np.arange(64), readout_set(S, np.arange(64), mode="random"), (1, 2, 3, 4, 6, 8)))
    if quick:
        cases = cases[:1]
    for name, A, ip, op, depths in cases:
        if quick:
            depths = depths[:2]
        D = distances_from(A, ip)[:, op]
        rows = []
        for L in depths:
            cov = np.where((D <= L).any(1))[0]
            acc = run(A, L, tk, op, inp=ip, epochs=20)
            pr = probe_accuracy(tk, cov)
            rows.append(dict(L=L, cover=float(cov.size / ip.size), acc=acc, probe=pr))
            print(f"  O4 {name} L={L}: cover={cov.size / ip.size:.2f} acc={acc:.3f} probe={pr:.3f}", flush=True)
        out[name] = rows
    return dict(cases=out, chance=tk[6])


def o5_window(quick=False):
    tk = task("digits")
    n = 2184
    G = random_regular(n, 6, 1)
    out = readout_set(G, np.arange(64))
    depths = (4, 8, 16, 32) if not quick else (4, 8)
    res = {}
    for act, gains in (("tanh", (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)), ("relu", (1.0, 1.414, 2.0))):
        if quick:
            gains = gains[:2]
        for g in gains:
            accs = {L: run(G, L, tk, out, gain=g, act=act, epochs=15) for L in depths}
            mf = mean_field_depth(g, act)
            res[f"{act} {g}"] = dict(act=act, gain=g, acc={str(k): v for k, v in accs.items()}, **mf)
            print(f"  O5 {act} gain={g}: chi1={mf['chi1']:.3f} xi={mf['xi']:.1f} " +
                  " ".join(f"L{k}={v:.3f}" for k, v in accs.items()), flush=True)
    return dict(rows=res, depths=list(depths), chance=tk[6])


def o6_layered(quick=False):
    """Tied wiring (one graph reused) vs a fresh random 6-regular graph in every layer."""
    tk = task("digits")
    n = 2184
    inp = np.arange(64)
    G = random_regular(n, 6, 1)
    out = readout_set(G, inp)
    fresh = [G] + [random_regular(n, 6, 100 + i) for i in range(7)]
    first = layered_reach(fresh, inp, out)
    depths = (1, 2, 3, 4) if not quick else (2, 3)
    tied = {L: run(G, L, tk, out) for L in depths}
    fr = {L: run(G, L, tk, out, per_layer=fresh) for L in depths}
    print(f"  O6 tied: " + " ".join(f"L{k}={v:.3f}" for k, v in tied.items()) +
          f" | fresh per layer (first reach {first}): " + " ".join(f"L{k}={v:.3f}" for k, v in fr.items()), flush=True)
    return dict(tied={str(k): v for k, v in tied.items()}, fresh={str(k): v for k, v in fr.items()},
                d_min_tied=int(cone_stats(G, inp, out, [1])["d_min"]), first_reach_fresh=first, chance=tk[6])


def o7_tasks(quick=False):
    """Feature-specific tasks on a sparser random graph, where inputs sit at different distances
    from the read-out. Single-pixel task: onset predicted at min_r d(j, r). XOR of two inputs needs
    one node that sees both: onset predicted at min_r max(d(i, r), d(j, r)), not at the union cone."""
    n = 4096
    G = random_regular(n, 4, 21)
    inp = np.arange(64)
    out = readout_set(G, inp)
    D = distances_from(G, inp)[:, out]
    near = D.min(1)
    i_near, j_far = int(np.argmin(near)), int(np.argmax(near))
    # a pair whose joint cone opens later than either single cone
    best = None
    for a in range(64):
        for b in range(a + 1, 64):
            joint = np.max(D[[a, b]], axis=0).min()
            gap = joint - max(near[a], near[b])
            if best is None or gap > best[0]:
                best = (gap, a, b, int(joint))
    _, xa, xb, joint = best
    res = {}
    specs = [("teacher", None), (f"pixel{i_near}", int(near[i_near])), (f"pixel{j_far}", int(near[j_far])),
             (f"xor{xa}_{xb}", joint), ("digits", int(D.min())), ("cancer", None)]
    if quick:
        specs = specs[1:3]
    for name, pred in specs:
        tk = task(name)
        ip = np.arange(tk[4])
        op = out if tk[4] == 64 else readout_set(G, ip)
        Dp = distances_from(G, ip)[:, op]
        if pred is None:
            pred = int(Dp.min())
        lo = max(1, pred - 2)
        accs = {L: run(G, L, tk, op, epochs=20) for L in range(lo, pred + 2)}
        on = onset_depth(accs, tk[6])
        extra = {}
        if name.startswith("xor"):
            extra = dict(union_cone=int(max(near[xa], near[xb])), joint_cone=joint)
        res[name] = dict(pred=pred, onset=on, chance=tk[6], acc={str(k): v for k, v in accs.items()}, **extra)
        print(f"  O7 {name}: predicted {pred} onset {on} " + " ".join(f"L{k}={v:.3f}" for k, v in accs.items()) +
              (f" (union cone {extra['union_cone']}, joint {joint})" if extra else ""), flush=True)
    return dict(rows=res, n=n, k=4)


def study(quick=False):
    import time
    QUICK["on"] = quick
    out = {}
    for key, fn in (("O1", o1_replicate), ("O6", o6_layered), ("O7", o7_tasks), ("O4", o4_coverage),
                    ("O3", o3_size_degree), ("O5", o5_window), ("O8", o8_xor), ("O9", o9_xor_delay)):
        t = time.time()
        out[key] = fn(quick)
        out[key]["seconds"] = round(time.time() - t, 1)
        print(f"{key} done in {out[key]['seconds']} s", flush=True)
    return out


def o8_xor(quick=False):
    """Follow-up to O7: why does XOR never switch on? A bias-free tanh network is an odd function of its
    input (f(-x) = -f(x)), and so is a linear read-out of it, while XOR(x_i, x_j) = sign(x_i x_j) is even.
    So no depth can fit it. With biases the symmetry is broken and the light-cone prediction applies:
    onset at the joint cone min_r max(d(i, r), d(j, r)). Pair A = the O7 pair; pair B = the pair whose joint
    cone opens earliest. Sanity check: both inputs wired straight to every read-out node."""
    n = 4096
    G = random_regular(n, 4, 21)
    inp = np.arange(64)
    out = readout_set(G, inp)
    D = distances_from(G, inp)[:, out]
    near = D.min(1)
    best, close = None, None
    for a in range(64):
        for b in range(a + 1, 64):
            joint = np.max(D[[a, b]], axis=0).min()
            gap = joint - max(near[a], near[b])
            if best is None or gap > best[0]:
                best = (gap, a, b, int(joint))
            if close is None or joint < close[0]:
                close = (int(joint), a, b)
    pairs = [("A", best[1], best[2], best[3]), ("B", close[1], close[2], close[0])]
    res = {}
    for tag, a, b, joint in pairs[: (1 if quick else 2)]:
        tk = task(f"xor{a}_{b}")
        uni = int(max(near[a], near[b]))
        depths = range(max(1, min(uni, joint) - 1), joint + (1 if quick else 3))
        acc = {L: run(G, L, tk, out, epochs=40) for L in depths}
        acc_b = {L: run(G, L, tk, out, epochs=40, bias=True) for L in depths}
        res[f"xor{a}_{b}"] = dict(pair=tag, joint_cone=joint, union_cone=uni, chance=tk[6],
                                  acc={str(k): v for k, v in acc.items()}, acc_bias={str(k): v for k, v in acc_b.items()},
                                  onset_bias=onset_depth(acc_b, tk[6]))
        print(f"  O8 xor{a}_{b} (union {uni}, joint {joint}): no bias " + " ".join(f"L{k}={v:.3f}" for k, v in acc.items()) +
              " | bias " + " ".join(f"L{k}={v:.3f}" for k, v in acc_b.items()), flush=True)
    a, b = pairs[0][1], pairs[0][2]
    tk = task(f"xor{a}_{b}")
    H = sp.lil_matrix((n, n))
    for r in out:
        H[a, r] = H[r, a] = 1
        H[b, r] = H[r, b] = 1
    H = H.tocsr()
    res["direct"] = {"no bias": run(H, 1, tk, out, epochs=40), "bias": run(H, 1, tk, out, epochs=40, bias=True)}
    print(f"  O8 direct wiring, 1 layer: {res['direct']}", flush=True)
    return res


def _xor_sensitivity(net, a, b, X, out, e=0.3):
    """Finite-difference sensitivity of the read-out states to inputs a and b at initialisation:
    max over read-out neurons of mean|dh/da| * mean|dh/db|."""
    def h(da, db):
        Z = X.copy()
        Z[:, a] += da
        Z[:, b] += db
        return net.forward(Z)[0][-1][out]
    h00, ha, hb = h(0, 0), h(e, 0), h(0, e)
    sa = np.abs(ha - h00).mean(1)
    sb = np.abs(hb - h00).mean(1)
    return float((sa * sb).max())


def o9_xor_delay(quick=False):
    """Why does XOR (with biases) switch on one layer after the joint cone? Ten input pairs on the O7 graph,
    chosen by how many read-out neurons see both inputs at the joint-cone depth J (k = 1, 2-5, >= 10).
    Distractor inputs are zeroed (clean task), so only the geometry of the two inputs matters.
    Three seeds at depth J and at J+1; sensitivity of the read-out to each input at initialisation."""
    n = 4096
    G = random_regular(n, 4, 21)
    inp = np.arange(64)
    out = readout_set(G, inp)
    D = distances_from(G, inp)[:, out]
    Dall = distances_from(G, inp)
    DR = set_distance(G, out)
    rng = np.random.default_rng(5)
    pairs = {}
    for a in range(64):
        for b in range(a + 1, 64):
            Jv = np.max(D[[a, b]], axis=0)
            J = int(Jv.min())
            pairs[(a, b)] = (J, int((Jv == J).sum()))
    sel = []
    for lo, hi, m in ((1, 1, 4), (2, 5, 4), (10, 99, 2)):
        c = [p for p, (J, k) in pairs.items() if lo <= k <= hi]
        rng.shuffle(c)
        sel += c[:m]
    if quick:
        sel = sel[:1]
    seeds = (0,) if quick else (0, 1, 2)
    rows = []
    for a, b in sel:
        J, k = pairs[(a, b)]
        tk = list(task(f"xor{a}_{b}"))
        for i in (0, 2):
            Z = np.zeros_like(tk[i])
            Z[:, [a, b]] = tk[i][:, [a, b]]
            tk[i] = Z
        tk = tuple(tk)
        meet = np.maximum(Dall[a], Dall[b])
        row = dict(a=a, b=b, J=J, k=k, k_next=int((np.max(D[[a, b]], axis=0) <= J + 1).sum()),
                   meeting_nodes=int((meet + DR <= J).sum()))
        for L in (J, J + 1):
            accs, ss = [], []
            for s in seeds:
                net = SparseNet([G] * L, inp, out, 2, bias=True, seed=s)
                ss.append(_xor_sensitivity(net, a, b, tk[0][:200], out))
                accs.append(run(G, L, tk, out, bias=True, epochs=40, seed=s))
            row[f"L{L - J}"] = dict(acc=accs, sens=ss)
        rows.append(row)
        print(f"  O9 xor{a}_{b} J={J} k={k}: at J " + " ".join(f"{x:.2f}" for x in row["L0"]["acc"]) +
              " | at J+1 " + " ".join(f"{x:.2f}" for x in row["L1"]["acc"]), flush=True)
    return dict(rows=rows)
