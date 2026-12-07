"""Journal-style figures + numbers for the turbulence paper, from docs/results/turbulence/results.json."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from nprime.turbulence import analysis as A

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "..", "results", "turbulence", "results.json")))
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 7.5})
C = {"NREL 256^3 (public DNS)": "#1f5fbf", "Own DNS 128^3": "#d9541e", "Own DNS 256^3": "#0a8f6f"}
LBL = {"NREL 256^3 (public DNS)": "NREL 256$^3$", "Own DNS 128^3": "own DNS 128$^3$", "Own DNS 256^3": "own DNS 256$^3$"}
F = os.path.join(HERE, "figs")

# fig 1: exponents and anomaly
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
p = np.linspace(0, 8.4, 100)
ax[0].plot(p, p / 3, "k--", lw=0.8, label="K41")
ax[0].plot(p, A.m_sl(p), color="0.5", lw=1, label="She–Lévêque")
ax[1].plot(p, A.m_sl(p) - p / 3, color="0.5", lw=1)
ax[1].axhline(0, color="k", ls="--", lw=0.8)
for t, c in R["fields"].items():
    for w, mk in (("L", "o"), ("T", "s")):
        z, dz = np.array(c["zeta_" + w]), np.array(c["dzeta_" + w])
        kw = dict(fmt=mk, color=C[t], ms=3.5, mfc=C[t] if w == "L" else "white", capsize=0, lw=0.8)
        ax[0].errorbar(A.PS, z, dz, label=f"{LBL[t]} {'long.' if w == 'L' else 'trans.'}", **kw)
        ax[1].errorbar(A.PS, z - A.PS / 3, dz, **kw)
s = R["sabra"]["1e-09"]
ax[0].errorbar(A.PS, s["zeta"], s["dzeta"], fmt="D", color="#7b4fc0", ms=3, label="Sabra, Re=$10^9$")
ax[1].errorbar(A.PS, np.array(s["zeta"]) - A.PS / 3, s["dzeta"], fmt="D", color="#7b4fc0", ms=3)
ax[0].set_xlabel("$p$"); ax[0].set_ylabel(r"$\zeta_p$ (ESS, $\zeta_3=1$)")
ax[1].set_xlabel("$p$"); ax[1].set_ylabel(r"$\zeta_p-p/3$")
ax[0].legend(loc="upper left", fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(F, "exponents.pdf"))

# fig 2: bridge (Sabra) + onset (DNS)
b = R["bridge"]
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
tags = list(R["sabra"]); nu = np.array([float(t) for t in tags]); Fg = np.array([R["sabra"][t]["F_grad"] for t in tags])
ax[0].loglog(1 / nu, Fg, "o", color="#7b4fc0", ms=4, label="Sabra")
m = nu <= 1e-3; x = 1 / nu[m]; x0, y0 = x[-1], Fg[m][-1]
sty = {"log-Poisson (beta, C free)": ("#0a8f6f", "-"), "p-model": ("#7b4fc0", ":"), "K62 log-normal": ("#c99a1a", "--"), "She-Leveque": ("#c0392b", "-.")}
for n, chi in b["sabra_pred"].items():
    ax[0].loglog(x, y0 * (x / x0) ** chi, color=sty[n][0], ls=sty[n][1], lw=1, label=f"{n.replace(' (beta, C free)', '')}: {chi:.3f}")
ax[0].set_xlabel(r"$\mathrm{Re}=1/\nu$"); ax[0].set_ylabel("gradient flatness")
ax[0].legend(fontsize=6.5, loc="upper left")
em = R["emergence_dns"]
Rl = np.array([e["Re_lam"] for e in em]); F4 = np.array([e["M"]["4"] for e in em]); dF = np.array([e["Msd"]["4"] for e in em]); S3 = np.array([e["M"]["3"] for e in em])
ax[1].errorbar(Rl, F4, dF, fmt="o", color="#d9541e", ms=4, label=r"$F(\partial_x u)$, DNS series")
ax[1].plot(Rl, -S3 * 10, "^", color="#c99a1a", ms=4, label=r"$-10\,S(\partial_x u)$")
for t, c in R["fields"].items():
    ax[1].plot(c["Re_lam"], c["grad"]["4"], "s", color=C[t], ms=5, label=LBL[t])
ax[1].axhline(3, color="k", ls=":", lw=0.8)
ax[1].axvline(b["dns_onset"], color="#c0392b", ls="--", lw=0.8)
ax[1].set_xscale("log"); ax[1].set_xlabel(r"$\mathrm{Re}_\lambda$"); ax[1].set_ylabel("flatness / skewness")
ax[1].legend(fontsize=6.5, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(F, "bridge_onset.pdf"))

# fig 3: entropy
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
for t, c in R["fields"].items():
    ax[0].semilogx(np.array(c["rr"]) / c["eta"], c["KL"], "o-", color=C[t], ms=3, lw=0.8, label=LBL[t])
    ax[1].loglog(np.array(c["F"]) - 3, c["KL"], "o", color=C[t], ms=3.5, label=LBL[t])
first = True
for t in ("1e-05", "1e-06", "1e-07", "1e-08", "1e-09"):
    s = R["sabra"][t]; i = s["idx"]
    Fx = np.array(s["F"])[i] - 3; K = np.array(s["KL"])[i]; ok = Fx > 0
    ax[1].loglog(Fx[ok], K[ok], "D", color="#7b4fc0", ms=2.5, alpha=0.7, label="Sabra (inertial shells)" if first else None); first = False
cK = np.array(R["castaing"])
ax[1].loglog(cK[:, 1] - 3, cK[:, 0], "k-", lw=1, label="Castaing log-normal mixture")
ax[0].set_xlabel(r"$r/\eta$"); ax[0].set_ylabel(r"$D_{\mathrm{KL}}(P_r\,\|\,\mathcal{N})$ [nats]")
ax[1].set_xlabel(r"$F-3$"); ax[1].set_ylabel(r"$D_{\mathrm{KL}}$ [nats]")
ax[0].legend(); ax[1].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(F, "entropy.pdf"))

# fig 4: HVG
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
c = R["fields"]["NREL 256^3 (public DNS)"]
k = np.arange(len(c["hvg"]["u"]))
for i, (key, ttl) in enumerate((("u", "velocity"), ("eps", r"$\log\varepsilon$"))):
    d = np.array(c["hvg"][key], float); sd = np.array(c["hvg"][key + "_sur"], float)
    ax[i].semilogy(k[2:], d[2:] / d.sum(), "o-", color="#1f5fbf", ms=3, lw=0.8, label="DNS")
    ax[i].semilogy(k[2:], sd[2:] / sd.sum(), "s--", color="#d9541e", ms=3, lw=0.8, mfc="white", label="phase surrogate")
    ax[i].semilogy(k[2:], (1 / 3) * (2 / 3) ** (k[2:] - 2), "k:", lw=0.8, label="i.i.d. (exact)")
    ax[i].set_xlim(1.5, 22); ax[i].set_xlabel("degree $k$"); ax[i].set_ylabel("$P(k)$"); ax[i].set_title(ttl, fontsize=9); ax[i].legend()
fig.tight_layout(); fig.savefig(os.path.join(F, "hvg.pdf"))
print("ok")
