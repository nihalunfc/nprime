"""Study C1 follow-up: growth of structure (f sigma8) for the expansion-history fits.

Data: the six SDSS-family RSD measurements quoted in the SDSS final cosmology paper (eBOSS
Collaboration 2021, arXiv:2007.08991), read from the public compilation
corentinravoux/growth_review (fsigma8_sdss_final.txt), at the effective redshifts of those analyses
(0.15, 0.38, 0.51, 0.70, 0.85, 1.48). Correlations between the two BOSS bins are ignored.
For each model the background (Om, h, w0, wa ...) is fixed at its BAO+CMB+SN best fit; linear growth
D'' + (2 + dlnE/dlna) D' = 1.5 Om(a) D is integrated in ln a from the matter era; sigma8 today is
the one free parameter (fitted in closed form). Planck 2018 (LCDM, TT,TE,EE+lowE+lensing) gives
sigma8 = 0.811 +- 0.006, S8 = 0.832 +- 0.013.
    python -m nprime.cosmo_growth -> docs/results/C1_growth.json
"""
import json, math, os, urllib.request
import numpy as np
from .cosmo import hubble_E, OMEGA_R_H2

URL = "https://raw.githubusercontent.com/corentinravoux/growth_review/main/growth_review/data/measurements/fsigma8_sdss_final.txt"
ZEFF = {"MGS": 0.15, "BOSS@0.2": 0.38, "BOSS@0.4": 0.51, "eBOSS_LRG": 0.70, "eBOSS_ELG": 0.85, "EBOSS_QSO": 1.48}


def load():
    p = os.path.expanduser("~/.cache/nprime/growth/fsigma8_sdss_final.txt")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True); urllib.request.urlretrieve(URL, p)
    rows = []
    for line in open(p):
        if line.startswith("#") or not line.strip():
            continue
        lab, zmin, zmax, fs8, err = line.split()
        key = lab if lab != "BOSS" else f"BOSS@{float(zmin):.1f}"
        rows.append((key, ZEFF[key], float(fs8), float(err)))
    return rows


def growth(model, p, z):
    lna = np.linspace(math.log(1e-3), 0, 4000)
    a = np.exp(lna)
    E = hubble_E(model, p, a=a, lna=lna)
    dlnE = np.gradient(np.log(E), lna)
    Om_a = p[0] * a ** -3 / E ** 2
    D = np.empty_like(lna); Dp = np.empty_like(lna)
    D[0] = a[0]; Dp[0] = a[0]
    h = lna[1] - lna[0]
    def rhs(i, d, dp):
        return dp, -(2 + dlnE[i]) * dp + 1.5 * Om_a[i] * d
    for i in range(len(lna) - 1):   # Heun step on the grid
        k1 = rhs(i, D[i], Dp[i]); d1 = D[i] + h * k1[0]; p1 = Dp[i] + h * k1[1]
        k2 = rhs(i + 1, d1, p1)
        D[i + 1] = D[i] + h * (k1[0] + k2[0]) / 2; Dp[i + 1] = Dp[i] + h * (k1[1] + k2[1]) / 2
    lz = np.log(1 / (1 + np.asarray(z)))
    Dz = np.interp(lz, lna, D) / D[-1]; fz = np.interp(lz, lna, Dp / D)
    return Dz * fz          # f sigma8 / sigma8,0


def run(combo="BAO+CMB+SN"):
    data = load(); z = np.array([r[1] for r in data]); y = np.array([r[2] for r in data]); e = np.array([r[3] for r in data])
    R = json.load(open(os.path.join(os.path.dirname(__file__), "..", "docs", "results", "C1_cosmology.json")))["fits"][combo]
    out = dict(data=[dict(label=r[0], z=r[1], fs8=r[2], err=r[3]) for r in data], combo=combo, planck_lcdm=dict(sigma8=0.811, err=0.006, S8=0.832, S8_err=0.013), models={})
    for model, fit in R.items():
        p = list(fit["best"].values())
        g = growth(model, p, z)
        s8 = float((g * y / e ** 2).sum() / (g * g / e ** 2).sum()); s8e = float(1 / math.sqrt((g * g / e ** 2).sum()))
        chi2 = float((((y - s8 * g) / e) ** 2).sum())
        S8 = s8 * math.sqrt(p[0] / 0.3)
        out["models"][model] = dict(best=fit["best"], sigma8=s8, sigma8_err=s8e, S8=S8, S8_err=s8e * math.sqrt(p[0] / 0.3), chi2=chi2, dof=len(y) - 1)
        print(model, round(s8, 3), round(s8e, 3), round(S8, 3), round(chi2, 2))
    l = out["models"].get("lcdm")
    if l:
        out["lcdm_vs_planck_sigma"] = (0.811 - l["sigma8"]) / math.hypot(0.006, l["sigma8_err"])
    return out


if __name__ == "__main__":
    r = run()
    json.dump(r, open("docs/results/C1_growth.json", "w"), indent=1)
    print("LCDM growth vs Planck sigma8:", r.get("lcdm_vs_planck_sigma"))
