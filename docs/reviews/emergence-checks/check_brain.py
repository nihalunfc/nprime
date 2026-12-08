"""Independent check (review 2026-12-08) of Sec. "Neurons, brain areas, brain" in
"When is something emergent?" v2.0. Does not import nprime.

Reads the three Steinmetz et al. (2019) NWB files (DANDI:000017, S3 blobs) given on the command line,
keeps quality >= 2 units outside 'root' in areas with >= 20 such units, bins spikes in the
spontaneous intervals, binarises, and recomputes: unit/area/bin counts, the one-mode
(hierarchy-theorem) prediction of inter-area correlations from the regularised precision matrix
(Pearson r and size ratio), the renormalised coupling g2 and its amplification, the Gaussian
brain-level information from variance ratios, plug-in area/brain information over circular-shift
nulls, and the strict sub-Gaussian ratio of area macros. The linear algebra uses Schur complements
and an eigen-decomposition rather than the study's explicit solves.
"""
import sys
import math
import collections
import numpy as np
import h5py
from scipy.special import logsumexp


def load(path, binsize):
    f = h5py.File(path, "r")
    d = lambda x: x.decode() if isinstance(x, bytes) else str(x)
    loc = [d(x) for x in f["general/extracellular_ephys/electrodes/location"][:]]
    eid = list(f["general/extracellular_ephys/electrodes/id"][:])
    where = dict(zip(eid, loc))
    peak = f["units/peak_channel"][:, 0]
    qual = f["units/phy_annotations"][:].ravel()
    area = np.array([where.get(p, "?") for p in peak])
    st = f["units/spike_times"][:]
    end = f["units/spike_times_index"][:]
    beg = np.r_[0, end[:-1]]
    iv = list(zip(f["intervals/spontaneous/start_time"][:], f["intervals/spontaneous/stop_time"][:]))
    ok = [i for i in range(len(peak)) if qual[i] >= 2 and area[i] not in ("root", "?")]
    cnt = collections.Counter(area[ok])
    areas = sorted([a for a, c in cnt.items() if c >= 20], key=lambda a: -cnt[a])
    units = [i for i in ok if area[i] in areas]
    edges = [np.arange(a, b + 1e-9, binsize) for a, b in iv]
    B = np.array([np.concatenate([np.histogram(st[beg[i]:end[i]], e)[0] for e in edges]) for i in units]) > 0
    return B.astype(np.int16), area[units], areas


def gaussC(R):
    return 0.5 * (R - 1 - math.log(R))


def kl_plugin(a, b, K):
    pa = np.bincount(a, minlength=K) + 0.5
    pb = np.bincount(b, minlength=K) + 0.5
    pa, pb = pa / pa.sum(), pb / pb.sum()
    return float(pa @ np.log(pa / pb))


def subg(x):
    x = x - x.mean()
    s2 = x.var()
    hs = np.logspace(-3, 1.5, 400) / math.sqrt(s2)
    return float(min(min(s2 * h * h / (2 * (logsumexp(s * h * x) - math.log(len(x)))) for h in hs) for s in (1, -1)))


def analyse(B, lab, areas, rng, full=True):
    X = B.astype(float)
    n, T = X.shape
    C = np.cov(X)
    C += 1e-3 * np.mean(np.diag(C)) * np.eye(n)
    w, V = np.linalg.eigh(C)
    P = (V / w) @ V.T                     # precision matrix
    blocks = [np.flatnonzero(lab == a) for a in areas]
    K = len(blocks)
    one = [np.ones(len(b)) for b in blocks]
    # isolated-block covariance = inverse of the diagonal precision block
    Sb = [np.linalg.inv(P[np.ix_(b, b)]) for b in blocks]
    chi = np.array([o @ S @ o for o, S in zip(one, Sb)])
    wv = [S @ o / c for S, o, c in zip(Sb, one, chi)]
    Gam = np.array([[0.0 if i == j else -wv[i] @ P[np.ix_(blocks[i], blocks[j])] @ wv[j] for j in range(K)] for i in range(K)])
    Cpred = np.linalg.inv(np.diag(1 / chi) - Gam)
    Agg = np.zeros((K, n))
    for i, b in enumerate(blocks):
        Agg[i, b] = 1
    Cmeas = Agg @ C @ Agg.T
    cor = lambda M: M / np.sqrt(np.outer(np.diag(M), np.diag(M)))
    iu = np.triu_indices(K, 1)
    a, p = cor(Cmeas)[iu], cor(Cpred)[iu]
    r = float(np.corrcoef(a, p)[0, 1])
    size = float(a @ p / (a @ a))
    sq = np.sqrt(chi)
    g2 = float(np.linalg.eigvalsh(sq[:, None] * Gam * sq[None, :]).max())
    chi0 = np.array([np.sum(1 / np.diag(P)[b]) for b in blocks])
    sq0 = np.sqrt(chi0)
    g2b = float(np.linalg.eigvalsh(sq0[:, None] * Gam * sq0[None, :]).max())
    Rm = float(Cmeas.sum() / np.trace(Cmeas))
    Rp = float(Cpred.sum() / np.trace(Cpred))
    out = dict(n=n, K=K, T=T, r=r, size=size, g2=g2, amp=g2 / g2b, Cg_meas=gaussC(Rm), Cg_pred=gaussC(Rp))
    if full:
        Ca, sgs = [], []
        for b in blocks:
            Mb = B[b].sum(0)
            nul = np.concatenate([np.array([np.roll(row, rng.integers(T)) for row in B[b]]).sum(0) for _ in range(20)])
            Ca.append(kl_plugin(Mb, nul, len(b) + 1))
            sgs.append(subg(Mb.astype(float)))
        Mall = np.array([B[b].sum(0) for b in blocks])
        S = Mall.sum(0)
        nul = [np.array([np.roll(m, rng.integers(T)) for m in Mall]).sum(0) for _ in range(20)]
        C2 = kl_plugin(S, np.concatenate(nul), n + 1)
        floor = float(np.mean([kl_plugin(nul[i], np.concatenate(nul[:i] + nul[i + 1:]), n + 1) for i in range(5)]))
        top = int(np.argmax(Ca))
        out.update(Ca_min=min(Ca), Ca_max=max(Ca), Ca_top=areas[top], Ca_top_n=len(blocks[top]), n_emergent=sum(c >= 1 for c in Ca),
                   C2=C2 - floor, subg_min=min(sgs), subg_max=max(sgs))
    return out


rng = np.random.default_rng(11)
tot_units, all_areas = 0, set()
for path in sys.argv[1:]:
    for bs in (0.05, 0.02, 0.1):
        B, lab, areas = load(path, bs)
        res = analyse(B, lab, areas, rng, full=True)
        if bs == 0.05:
            tot_units += res["n"]
            all_areas |= set(areas)
        print(path.split("/")[-1][:8], "bin %.2f" % bs, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
print("total units (50 ms): %d   distinct areas: %d  %s" % (tot_units, len(all_areas), sorted(all_areas)))
