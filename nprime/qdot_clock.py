"""Study QD1: time count of a published quantum-dot clock (pre-registration docs/research/QDOT_CLOCK_PREREG.md).

Data (not ours, MIT licence): Wadhia, Meier, ..., Ares, PRL 135, 200407 (2025); traces, state
assignments and fitted generators at github.com/aspects-quantum/equilibrium-clock-public.
Clone that repository and pass its data/ folder as --data. Nothing from it is committed here.

Readouts (stationary increments pooled over all start samples):
  K  net cycle counter = net flux across the link between sensor levels 0 and 1
  A  jump counter (number of state changes the sensor records)
  R  relaxation: state at lag t after the dot entered state 0
Model predictions use each trace's own fitted generator M (M[j, i] = rate i -> j).

Run: python -m nprime.qdot_clock --data /path/to/equilibrium-clock-public/data --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
from scipy.linalg import expm
from scipy.special import xlogy

F0 = 1.14218
NLAG = 60


def mi_rows(P):
    P = np.asarray(P, float)
    pm = P.mean(0)
    return float(-xlogy(pm, pm).sum() - np.mean(-xlogy(P, P).sum(1)))


def mi_counts(C):
    """Plug-in I(t; R) from a count table (rows = equally weighted lags), Miller-Madow corrected."""
    C = np.asarray(C, float)
    P = C / C.sum(1, keepdims=True)
    I = mi_rows(P)
    n = C.sum(1)
    # Miller-Madow: H_hat + (m-1)/(2n); I = H(mix) - mean H(row)
    mrow = (C > 0).sum(1)
    mmix = (P.mean(0) > 0).sum()
    nmix = n.sum()
    I_mm = I + (mmix - 1) / (2 * nmix) - float(np.mean((mrow - 1) / (2 * n)))
    return max(I_mm, 0.0)


# ------------------------------------------------------------------ model (exact)
def model_counter_NT(W, C, lags_s, nsub=8, return_rows=False):
    """Exact N_T for counter K (jump i->j adds C[i,j]) at given lags (seconds), steady start."""
    d = len(W)
    L = W.T - np.diag(W.sum(1))
    w, v = np.linalg.eig(L)
    pi = np.real(v[:, np.argmin(np.abs(w))]); pi = np.abs(pi) / np.abs(pi).sum()
    out = W.sum(1); Lam = float(out.max()) * 1.05
    T = lags_s[-1]
    Kmax = int(Lam * T + 10 * math.sqrt(Lam * T + 1) + 20)
    neg = bool((C < 0).any())
    lo = Kmax if neg else 0
    nK = (2 * Kmax + 1) if neg else (Kmax + 1)
    Q = np.zeros((d, nK)); Q[:, lo] = pi
    stay = 1 - out / Lam

    def jump(Q):
        R = Q * stay[:, None]
        for i in range(d):
            for j in range(d):
                if i != j and W[i, j] > 0:
                    s = int(C[i, j]); pr = W[i, j] / Lam
                    if s == 0:
                        R[j] += pr * Q[i]
                    elif s > 0:
                        R[j, s:] += pr * Q[i, :-s]
                    else:
                        R[j, :s] += pr * Q[i, -s:]
        return R

    def advance(Q, h):
        mu = Lam * h; nmax = int(mu + 10 * math.sqrt(mu) + 20)
        wgt = math.exp(-mu); acc = wgt * Q; cur = Q
        for n in range(1, nmax + 1):
            cur = jump(cur); wgt *= mu / n; acc = acc + wgt * cur
        return acc

    rows = []; tprev = 0.0
    for tl in lags_s:
        h = tl - tprev
        for _ in range(nsub):
            Q = advance(Q, h / nsub)
        tprev = tl
        rows.append(Q.sum(0))
    rows = np.array(rows)
    Kv = np.arange(nK) - lo
    last = rows[-1]
    mean = float((last * Kv).sum()); var = float((last * Kv ** 2).sum() - mean ** 2)
    if return_rows:
        return rows, Kv
    return math.exp(mi_rows(rows)), mean / T, var / (2 * T), pi


def schnakenberg(W, pi):
    s = 0.0
    for i in range(len(W)):
        for j in range(len(W)):
            if i != j and W[i, j] > 0 and W[j, i] > 0:
                a, b = pi[i] * W[i, j], pi[j] * W[j, i]
                s += (a - b) * math.log(a / b) / 2
    return s


# ------------------------------------------------------------------ data
def counters(states):
    ds = np.diff(states)
    A = np.concatenate([[0], np.cumsum(ds != 0)])
    up = (states[:-1] == 0) & (states[1:] == 1)
    dn = (states[:-1] == 1) & (states[1:] == 0)
    K = np.concatenate([[0], np.cumsum(up.astype(int) - dn.astype(int))])
    return K, A


def data_counter_NT(R, lag_idx):
    tabs = []
    allv = []
    for k in lag_idx:
        inc = R[k:] - R[:-k]
        allv.append(inc)
    lo = min(int(v.min()) for v in allv); hi = max(int(v.max()) for v in allv)
    C = np.array([np.bincount(v - lo, minlength=hi - lo + 1) for v in allv])
    I = mi_counts(C)
    last = allv[-1].astype(float)
    return math.exp(I), float(last.mean()), float(last.var())


def data_relax_NT(states, lag_idx):
    ent = np.where((states[1:] == 0) & (states[:-1] != 0))[0] + 1
    ent = ent[ent + lag_idx[-1] < len(states)]
    C = np.array([np.bincount(states[ent + k], minlength=3) for k in lag_idx])
    return math.exp(mi_counts(C)), len(ent)


def block_boot(fn, n, B=40, nblk=8, seed=0):
    """Contiguous-block bootstrap of a trace: resample nblk blocks and concatenate (increments
    across joins are dropped by recomputing on each block and pooling counts)."""
    rng = np.random.default_rng(seed)
    return [fn(rng.integers(0, nblk, nblk)) for _ in range(B)]


def analyse_trace(path, Ts=(60.0, 300.0), boot=40):
    st = np.load(os.path.join(path, "B-V-K3", "states.npy"), allow_pickle=False).astype(int)
    tt = np.load(os.path.join(path, "B-V-K3", "time.npy"), allow_pickle=False)
    snr = float(np.load(os.path.join(path, "B-V-K3", "RO_SNR.npy"), allow_pickle=False))
    M = np.load(os.path.join(path, "B-V-K3", "M.npy"), allow_pickle=False)
    W = M.T.copy(); np.fill_diagonal(W, 0); W = np.clip(W, 0, None)
    dt = float((tt[-1] - tt[0]) / (len(tt) - 1))
    K, A = counters(st)
    CK = np.zeros((3, 3), int); CK[0, 1] = 1; CK[1, 0] = -1
    CA = (1 - np.eye(3)).astype(int)
    res = dict(path=path, snr=snr, dt=dt, n=len(st), M=M.tolist())
    for T in Ts:
        nT = int(round(T / dt))
        lag_idx = np.unique(np.round(np.arange(1, NLAG + 1) * nT / NLAG).astype(int))
        lags_s = lag_idx * dt
        r = {}
        for name, R, C in (("K", K, CK), ("A", A, CA)):
            NTm, Jm, Dm, pi = model_counter_NT(W, C, lags_s)
            NTd, mean_d, var_d = data_counter_NT(R, lag_idx)
            # block bootstrap: split into 8 blocks, recompute on resampled block sets (pooled counts)
            nb = max(2, min(8, int(len(R) / (2 * lag_idx[-1])))); edges = np.linspace(0, len(R), nb + 1).astype(int)
            blocks = [R[edges[b]:edges[b + 1]] for b in range(nb)]
            def boot_once(sel):
                allv = [np.concatenate([blocks[b][k:] - blocks[b][:-k] for b in sel if len(blocks[b]) > k])
                        for k in lag_idx]
                if any(len(v) == 0 for v in allv):
                    return float("nan")
                lo = min(int(v.min()) for v in allv); hi = max(int(v.max()) for v in allv)
                Cc = np.array([np.bincount(v - lo, minlength=hi - lo + 1) for v in allv])
                return math.exp(mi_counts(Cc))
            bs = [b for b in block_boot(boot_once, len(R), B=boot, nblk=nb) if b == b]
            sig = schnakenberg(W, pi)
            Tl = float(lags_s[-1])
            S_data = (mean_d / Tl) ** 2 / (var_d / Tl) if var_d > 0 else float("nan")
            r[name] = dict(NT_model=NTm, NT_data=NTd,
                           NT_boot_lo=float(np.percentile(bs, 2.5)) if bs else None,
                           NT_boot_hi=float(np.percentile(bs, 97.5)) if bs else None, n_blocks=nb,
                           J_model=Jm, D_model=Dm, Sigma_clock=sig * Tl,
                           ceiling_clock=F0 + math.sqrt(sig * Tl / (4 * math.pi)),
                           S_data=S_data, S_model=Jm ** 2 / (2 * Dm) if Dm > 0 else float("nan"),
                           NT_from_S=math.sqrt(max(S_data, 0) * Tl / (2 * math.pi)) + 0.37 if S_data == S_data else None)
        # relaxation from a known start in state 0
        L = M
        lag_r = np.arange(1, NLAG + 1)  # one sample per lag, T = 60 samples (~1 s)
        P = np.array([expm(L * (k * dt))[:, 0] for k in lag_r])
        w, v = np.linalg.eig(L); pi = np.real(v[:, np.argmin(np.abs(w))]); pi = np.abs(pi) / np.abs(pi).sum()
        NTr, nent = data_relax_NT(st, lag_r)
        r["R"] = dict(NT_data=NTr, NT_model=math.exp(mi_rows(P)), entries=int(nent),
                      bound_D0=float(-math.log(pi[0])), lnNT_data=math.log(NTr),
                      meanD_model=float(np.mean([np.sum(xlogy(p, p) - xlogy(p, pi)) for p in P])))
        res[f"T{int(T)}"] = r
    return res


def run(data, out, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    paths = sorted(p for p in glob.glob(os.path.join(data, "*bias", "*")) if os.path.isdir(os.path.join(p, "B-V-K3")))
    rows = []
    for p in paths:
        r = analyse_trace(p)
        r["bias_folder"] = os.path.basename(os.path.dirname(p)); r["id"] = os.path.basename(p)
        rows.append(r)
        k = r["T60"]["K"]; a = r["T60"]["A"]; rr = r["T60"]["R"]
        log(f"{r['bias_folder']:>12} {r['id']} SNR {r['snr']:4.1f} | K60 data {k['NT_data']:.3f} model {k['NT_model']:.3f} "
            f"ceil {k['ceiling_clock']:.3f} | A60 data {a['NT_data']:.2f} model {a['NT_model']:.2f} fromS {a['NT_from_S']:.2f} "
            f"| R lnNT {rr['lnNT_data']:.3f} <= {rr['bound_D0']:.3f}")
    R = {"study": "QD1 quantum-dot clock time count", "rows": rows, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, "QD1_qdot_clock.json"), "w") as f:
        json.dump(R, f, indent=1)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="docs/results")
    a = ap.parse_args()
    run(a.data, a.out)


def summarize(R, data=None):
    """Registered verdicts QD-H1..H5 from a results dict."""
    rows = R["rows"]
    out = {}
    h1 = []
    for r in rows:
        for T in ("T60", "T300"):
            k = r[T]["K"]
            if k["NT_model"] >= 1.5:
                h1.append(abs(k["NT_data"] / k["NT_model"] - 1) <= 0.15)
    out["H1"] = dict(n=len(h1), within15=int(sum(h1)), frac=(sum(h1) / len(h1)) if h1 else None,
                     note="counter law, cases with model N_T >= 1.5")
    # also the full comparison regardless of size
    ratios = [r[T]["K"]["NT_data"] / r[T]["K"]["NT_model"] for r in rows for T in ("T60", "T300")]
    out["H1_all_ratio_range"] = [min(ratios), max(ratios)]
    v2 = [(r["bias_folder"], r["id"], T) for r in rows for T in ("T60", "T300")
          if (r[T]["K"]["NT_boot_hi"] or r[T]["K"]["NT_data"]) > r[T]["K"]["ceiling_clock"]]
    v2pt = [(r["bias_folder"], r["id"], T) for r in rows for T in ("T60", "T300")
            if r[T]["K"]["NT_data"] > r[T]["K"]["ceiling_clock"]]
    out["H2"] = dict(n=2 * len(rows), violations_upper_end=v2, violations_point=v2pt,
                     max_share=max((r[T]["K"]["NT_data"] - F0) / (r[T]["K"]["ceiling_clock"] - F0)
                                   for r in rows for T in ("T60", "T300")))
    low = [r for r in rows if r["bias_folder"] in ("0 bias",)]
    h3 = []
    for r in rows:
        for T in ("T60", "T300"):
            a = r[T]["A"]
            # recorder's entropy: the paper's lowest reported cost, 1e9 k_B per tick (Fig. 1a),
            # times this trace's tick rate (forward + backward ticks of the authors' tick lists)
            sens = None
            if data is not False:
                kk = os.path.join(r["path"], "B-V-K3")
                nt = len(np.load(os.path.join(kk, "lr_t.npy"), allow_pickle=False)) + len(np.load(os.path.join(kk, "rl_t.npy"), allow_pickle=False))
                sens = 1e9 * nt / (r["n"] * r["dt"])
            Tl = float(T[1:])
            full = F0 + math.sqrt(((sens or 0) + a["Sigma_clock"] / Tl) * Tl / (4 * math.pi))
            h3.append(dict(bias=r["bias_folder"], id=r["id"], T=T, NT_A=a["NT_data"], ceil_clock=a["ceiling_clock"],
                           sensor_entropy_rate=sens, ceil_full=full,
                           above_clock=a["NT_data"] > (a["ceiling_clock"]), above_full=a["NT_data"] > full))
    out["H3"] = dict(zero_bias=[x for x in h3 if x["bias"] == "0 bias"],
                     n_above_clock=sum(x["above_clock"] for x in h3), n=len(h3),
                     n_above_full=sum(x["above_full"] for x in h3))
    h4 = []
    for r in rows:
        for nm in ("A", "K"):
            x = r["T300"][nm]
            if x["NT_data"] >= 2 and x["NT_from_S"]:
                h4.append(dict(id=r["id"], readout=nm, NT=x["NT_data"], fromS=x["NT_from_S"],
                               ok=abs(x["NT_data"] / x["NT_from_S"] - 1) <= 0.15))
    out["H4"] = dict(n=len(h4), within15=sum(x["ok"] for x in h4),
                     frac=(sum(x["ok"] for x in h4) / len(h4)) if h4 else None,
                     ratio_range=[min(x["NT"] / x["fromS"] for x in h4), max(x["NT"] / x["fromS"] for x in h4)] if h4 else None)
    v5 = [r["id"] for r in rows if r["T60"]["R"]["lnNT_data"] > r["T60"]["R"]["bound_D0"]]
    out["H5"] = dict(n=len(rows), violations=v5,
                     max_share=max(r["T60"]["R"]["lnNT_data"] / r["T60"]["R"]["bound_D0"] for r in rows),
                     data_vs_model=[min(r["T60"]["R"]["NT_data"] / r["T60"]["R"]["NT_model"] for r in rows),
                                    max(r["T60"]["R"]["NT_data"] / r["T60"]["R"]["NT_model"] for r in rows)])
    # activity counter model agreement (not registered, descriptive)
    am = [r[T]["A"]["NT_data"] / r[T]["A"]["NT_model"] for r in rows for T in ("T60", "T300")]
    out["A_data_over_model"] = [min(am), float(np.median(am)), max(am)]
    hi = [r for r in rows if r["snr"] >= 5]
    am_hi = [r[T]["A"]["NT_data"] / r[T]["A"]["NT_model"] for r in hi for T in ("T60", "T300")]
    out["A_data_over_model_snr_ge5"] = [min(am_hi), float(np.median(am_hi)), max(am_hi)] if am_hi else None
    return out
