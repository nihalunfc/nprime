"""Study CP (sharp counting ceiling): rigorous two-sided bounds on the time count N_T = exp I(t; X_t),
t uniform on [0, T], for a current K_t of a Markov jump process (readout (state, K), K, or state).

Upper bound:  I(t;X) <= I(c;X) + I(xi;N_xi) + fp + trunc, c = cell index of t (M cells), where the
              within-cell term is bounded by the uniformisation clock: I(xi; Poisson(Lam xi)) <= mu (ln2/2 - 1/4),
              mu = Lam T/M (the jump sequence of the uniformised chain is independent of the clock).
Lower bound:  I(t;X) >= I(c;X)  (c is a function of t).
Cell-averaged laws are computed exactly by uniformisation with weights P(Poisson(mu) >= n+1)/mu.
"""
import math, numpy as np
from scipy.special import xlogy
F0 = 1.14218
U = 2.0**-53

def poi_pmf(mu, nmax):
    p = np.empty(nmax + 1); p[0] = math.exp(-mu)
    for n in range(1, nmax + 1): p[n] = p[n-1] * mu / n
    return p

def stationary(W):
    d = len(W); L = W - np.diag(W.sum(1))
    A = np.vstack([L.T, np.ones(d)]); b = np.zeros(d+1); b[-1] = 1
    return np.linalg.lstsq(A, b, rcond=None)[0]

def sigma_rate(W, pi):
    s = 0.0
    for i in range(len(W)):
        for j in range(len(W)):
            if i != j and W[i, j] > 0:
                s += pi[i]*W[i, j]*math.log(W[i, j]/W[j, i])
    return s

def certified(W, C, T, M, edges=None, readout='xK', start=None):
    """W: rate matrix (multigraph given as list of (i,j,rate,c) via edges if not None).
    Returns dict with I_grid (cell MI), cell term, fp/trunc budget, upper bound on N_T."""
    if edges is None:
        edges = [(i, j, W[i, j], int(C[i, j])) for i in range(len(W)) for j in range(len(W)) if i != j and W[i, j] > 0]
    d = max(max(e[0], e[1]) for e in edges) + 1
    out = np.zeros(d)
    for i, j, r, c in edges: out[i] += r
    Wm = np.zeros((d, d))
    for i, j, r, c in edges: Wm[i, j] += r
    pi = stationary(Wm)
    # entropy production on multigraph: pair each channel with its reverse (same index in list order k, k^1)
    sig = 0.0
    for k in range(0, len(edges), 2):
        (i, j, r1, c1), (j2, i2, r2, c2) = edges[k], edges[k+1]
        assert i == i2 and j == j2 and c2 == -c1
        sig += (pi[i]*r1 - pi[j]*r2)*math.log((pi[i]*r1)/(pi[j]*r2))
    Lam = float(out.max())
    mu_tot = Lam*T
    nmax = int(mu_tot + 12*math.sqrt(mu_tot + 1) + 40)
    cmax = max(abs(e[3]) for e in edges)
    Kmax = cmax*nmax + 1; nK = 2*Kmax + 1
    h = T/M; mu = Lam*h
    nloc = int(mu + 12*math.sqrt(mu + 1) + 30)
    pw = poi_pmf(mu, nloc)                       # e^{Lh} weights
    # cell-average weights c_n = P(Poi(mu) >= n+1)/mu, summed from the top (no cancellation)
    tail = np.cumsum(pw[::-1])[::-1]            # tail[n] = P(N >= n)
    cw = np.append(tail[1:], 0.0)/mu
    stay = 1 - out/Lam
    def jump(Q):
        R = Q*stay[:, None]
        for i, j, r, c in edges:
            pr = r/Lam
            if c == 0: R[j] += pr*Q[i]
            elif c > 0: R[j, c:] += pr*Q[i, :-c]
            else: R[j, :c] += pr*Q[i, -c:]
        return R
    P = np.zeros((d, nK)); P[:, Kmax] = pi if start is None else start
    rows = []
    for m in range(M):
        cur = P; nxt = pw[0]*P; avg = cw[0]*P
        for n in range(1, nloc + 1):
            cur = jump(cur); nxt = nxt + pw[n]*cur; avg = avg + cw[n]*cur
        rows.append(avg.ravel() if readout == 'xK' else (avg.sum(0) if readout == 'K' else avg.sum(1))); P = nxt
    R = np.array(rows)
    mass = R.sum(1)
    mix = R.mean(0)
    Hrows = -xlogy(R, R).sum(1); Hmix = -xlogy(mix, mix).sum()
    Igrid = Hmix - Hrows.mean()
    # budgets: Poisson-tail mass lost by truncation of local sums (per cell nloc) accumulates
    lost = float(1 - mass.min())
    cell = mu*(math.log(2)/2 - 0.25)              # I(xi; N_xi) bound, Poisson(Lam xi), xi~U[0,h]
    # fp: relative error per entry <= gamma_k with k ~ (nloc+2)*(deg+2)*M ops on nonneg numbers
    k = (nloc + 3)*(len(edges) + 3)*(M + 1)
    eps = k*U/(1 - k*U)
    fp = 2*eps*(Hmix + 1) + 2*eps*(Hrows.max() + 1)
    # lost mass delta: I changes by at most delta*ln(M) + h_b(delta) + delta*(Hmax+1) (continuity, generous)
    dl = max(lost, 1e-300)
    trunc = dl*math.log(M) + (-dl*math.log(dl) - (1-dl)*math.log1p(-dl)) + dl*(Hmix + 2) if lost > 0 else 0
    Iup = Igrid + cell + fp + trunc
    return dict(Igrid=Igrid, cell=cell, fp=fp, trunc=trunc, Iup=Iup, Nup=math.exp(Iup), Ngrid=math.exp(Igrid),
                Sigma=sig*T, ceiling=F0 + math.sqrt(max(sig*T, 0)/(4*math.pi)), Lam=Lam, M=M)

if __name__ == "__main__":
    import time
    # 2-state unicyclic: two channels between states 0,1; channel A counted +1, channel B counted 0
    def uni2(a1, b1, a2, b2):
        return [(0,1,a1,1),(1,0,b1,-1),(0,1,a2,0),(1,0,b2,0)]
    for M in [64, 256, 1024]:
        t0 = time.time(); r = certified(None, None, 10.0, M, edges=uni2(1,1,1,1))
        print(M, {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}, round(time.time()-t0, 2))
