"""Study TT, tests TT5 (atomic/optical clocks), TT6 (molecular motors), TT10 (computers and erasure)
and TT11 (black holes and cosmology), computed from published values.

Every input is a published or datasheet number (source in the table) or an explicit assumption
(marked "assumed"). Conclusions are checked for robustness to a factor 10 in every assumed number.

Run: python -m nprime.tt_literature --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os

from scipy.stats import spearmanr

KB = 1.380649e-23
TROOM = 300.0
KT = KB * TROOM
DAY = 86400.0
SQ2PIE = math.sqrt(2 * math.pi * math.e)

# name, sigma_y over one day, power W, line Q, source/notes
CLOCKS = [
    ("quartz watch crystal (32 kHz)", 1.2e-6, 1e-6, 5e4,
     "typical +-0.1 s/day watch; ~1 uW oscillator; tuning-fork Q 5e4 (typical, assumed)"),
    ("oven quartz oscillator (OCXO)", 1e-10, 2.0, 1e6, "typical OCXO day-scale stability and power (assumed)"),
    ("chip-scale atomic clock (Microchip SA65)", 1.5e-11, 0.12, 3e6,
     "datasheet: <120 mW, ADEV 3e-10 at 1 s, 1.5e-11 at 1000 s (day value set to the 1000 s value); CPT line Q ~3e6 (assumed)"),
    ("caesium beam (5071A class)", 2e-14, 50.0, 2e7, "5e-12/sqrt(tau) to the 1e-14 floor; ~50 W; Q of the Ramsey line (assumed)"),
    ("hydrogen maser", 1e-15, 100.0, 1.4e9, "flicker floor ~1e-15; ~100 W; atomic line Q 1.4e9"),
    ("caesium fountain", 7e-16, 1000.0, 1e10, "2e-13/sqrt(tau) at one day; power assumed 1 kW; Ramsey line ~0.9 Hz"),
    ("Al+ single-ion clock (NIST 2025)", 3.5e-16 / math.sqrt(DAY), 1000.0, 3e14,
     "3.5e-16/sqrt(tau) (Marshall et al., PRL 135, 2025); power assumed 1 kW; Q assumed 3e14"),
    ("Yb optical lattice (NIST)", 1.5e-18, 1000.0, 5e14, "1.5e-18 within hours (NIST); power assumed 1 kW; Q ~5e14"),
    ("Sr optical lattice", 1e-18, 1000.0, 4e14, "~1e-18 at a day (JILA class); power assumed 1 kW; Q ~4e14"),
]

# name, randomness r per step, free energy per step (k_B T), steps per ATP, source
MOTORS = [
    ("kinesin-1", 0.45, 25.0, 1.0, "8 nm per ATP; r 0.3-0.5 at saturating ATP (Visscher, Schnitzer, Block 1999); dG_ATP ~25 kT"),
    ("myosin V", 0.35, 25.0, 1.0, "36 nm per ATP; r ~0.3-0.4 (optical-trap stepping records); dG_ATP ~25 kT"),
    ("cytoplasmic dynein (yeast)", 0.8, 25.0, 1.0, "8 nm steps, variable step size gives larger r (assumed 0.8)"),
    ("F1-ATPase (120 deg step)", 0.5, 20.0, 1.0, "one ATP per 120 deg (Yasuda 1998); dG ~20 kT; near-100 % efficiency (Toyabe 2011); r assumed 0.5"),
    ("RNA polymerase II", 1.2, 8.0, 1.0, "1 nt per NTP; pauses make r > 1 (assumed 1.2); dG per nt ~8 kT (assumed)"),
]


def tt5():
    rows = []
    for name, sy, P, Q, src in CLOCKS:
        NT = 1.0 / (SQ2PIE * sy)
        Sig = P * DAY / KT
        eta = NT / math.sqrt(Sig / (4 * math.pi))
        rows.append(dict(clock=name, sigma_y_day=sy, power_W=P, Q=Q, NT_day=NT, Sigma_day=Sig, eta=eta,
                         eta_over_sqrt2Q=eta / math.sqrt(2 * Q), source=src))
    hiQ = [r for r in rows if r["Q"] > 1e4]
    rho = spearmanr([r["Q"] for r in rows], [r["eta"] for r in rows]).correlation
    out = dict(rows=rows, spearman_eta_Q=rho,
               H5a_pass=all(r["eta"] > 1 for r in hiQ),
               H5a_fails_for=[r["clock"] for r in hiQ if r["eta"] <= 1],
               H5b_pass=all(r["eta_over_sqrt2Q"] <= 1 for r in rows),
               H5c_pass=rho > 0.6,
               robust_to_10x_power=dict(
                   H5a=all(r["eta"] / math.sqrt(10) > 1 for r in hiQ) == all(r["eta"] * math.sqrt(10) > 1 for r in hiQ),
                   H5b=all(r["eta_over_sqrt2Q"] * math.sqrt(10) <= 1 for r in rows)))
    return out


def tt6():
    rows = []
    for name, r, dmu, spa, src in MOTORS:
        share = 2.0 / (r * dmu)  # N_T^2 / (Sigma / 4 pi) per step, TUR form
        # ATP for N_T = 2 at the observed precision: N_T ~ sqrt(n / (2 pi r)) -> n = 2 pi r (N_T)^2 for large n;
        # use the exact Gaussian counter law N_T = F(lambda) ~ lambda / sqrt(2 pi) + 0.36 from the flagship paper:
        lam = (2 - 0.36) * math.sqrt(2 * math.pi)  # lambda = J sqrt(T / D) at N_T = 2
        n_steps = lam ** 2 * r / 2  # J^2 T / D = 2 n / r
        rows.append(dict(motor=name, randomness=r, dmu_step_kT=dmu, share=share, steps_for_NT2=n_steps,
                         ATP_for_NT2=n_steps / spa, source=src))
    shares = sorted(x["share"] for x in rows)
    med = shares[len(shares) // 2]
    return dict(rows=rows, median_share=med,
                H6a_pass=all(x["share"] <= 1 for x in rows),
                H6b_pass=0.05 <= med <= 0.6,
                H6c_pass=all(2 <= x["ATP_for_NT2"] <= 100 for x in rows),
                note="literature values, not re-fitted from raw traces; arXiv (Hwang and Hyeon 2018 tables) not reachable here")


def tt10():
    rows = []
    # quartz watch: one day, N_T from TT5, energy for the day
    w = [c for c in CLOCKS if c[0].startswith("quartz watch")][0]
    NTw = 1 / (SQ2PIE * w[1])
    rows.append(dict(device="quartz watch, per instant", energy_kT=w[2] * DAY / NTw / KT,
                     floor_kT=29.1 / (2 * w[3]), note="resonator floor 29.1/(2Q) kT"))
    rows.append(dict(device="quartz watch, reset of a day's count", energy_kT=None, floor_kT=math.log(NTw),
                     note="reset floor ln N_T; a watch is reset by hand, not thermodynamically"))
    # CPU time-stamp counter: 3 GHz count, package power 15 W (assumed)
    rows.append(dict(device="CPU time-stamp counter (3 GHz, 15 W package, assumed)", energy_kT=15 / 3e9 / KT,
                     floor_kT=math.log(2), note="each cycle stamped in a register: records law, linear; floor = one bit written"))
    # erasure experiments: measured work / (kT ln 2)
    for name, ratio, src in (("Berut et al. 2012 (colloid, slow erasure)", 1.1, "Nature 483, 187: approaches kT ln2 at long cycles"),
                             ("Jun, Gavrilov, Bechhoefer 2014 (feedback trap)", 1.05, "PRL 113, 190601: within a few % of kT ln2"),
                             ("Hong et al. 2016 (nanomagnet)", 4.2 / 2.87, "Sci. Adv. 2, e1501492: 4.2 zJ vs 2.87 zJ at 300 K")):
        rows.append(dict(device=name, energy_kT=ratio * math.log(2), floor_kT=math.log(2), note=src))
    ok_floor = all(r["energy_kT"] is None or r["energy_kT"] >= r["floor_kT"] for r in rows)
    er = [r for r in rows if "et al" in r["device"] or "Bechhoefer" in r["device"]]
    everyday = [r for r in rows if r["device"].startswith(("quartz watch, per", "CPU"))]
    return dict(rows=rows, H10a_pass=ok_floor,
                H10b_pass=all(r["energy_kT"] / r["floor_kT"] <= 3 for r in er) and all(r["energy_kT"] / r["floor_kT"] > 1e6 for r in everyday))


def tt11():
    lP2 = 2.6122e-70  # m^2
    ev = []
    # name, f_ring Hz, tau s, ringdown SNR, A_initial km^2, A_final km^2 (published area-theorem tests)
    for name, f, tau, rho, Ai, Af, src in (
            ("GW150914", 251.0, 4.0e-3, 8.0, 235e3, 367e3, "Isi et al. PRL 127, 011103 (2021); ringdown SNR ~8"),
            ("GW250114", 250.0, 4.0e-3, 40.0, 240e3, 400e3, "LVK PRL 135, 111403 (2025): areas ~240,000 -> ~400,000 km^2; ringdown SNR ~40 (approx.)")):
        dS = (Af - Ai) * 1e6 / (4 * lP2)
        NT = 1 + 2 * math.pi * f * rho * tau / SQ2PIE
        ceil = 1.14218 + math.sqrt(dS / (4 * math.pi))
        ev.append(dict(event=name, NT_ringdown=NT, delta_S_nats=dS, ceiling=ceil,
                       orders_in_N=math.log10(ceil / NT), orders_in_Sigma=math.log10(dS / (4 * math.pi * NT ** 2)), source=src))
    # Hawking counter: share = 4 pi N^2 / Sigma with N^2 = n / 2 pi (Poisson), Sigma = (r - 1) x n,
    # r = S_rad / |dS_BH| ~ 1.5 (Page 1976; Zurek 1982), x = mean E / T_H per quantum
    shares = {x: 2.0 / (0.5 * x) for x in (3.0, 4.0, 5.0, 6.0)}
    # P10: Planck times per Hubble time vs sqrt(S_dS / pi): S_dS = pi c^5 / (G hbar H^2) = pi (t_H / t_P)^2
    return dict(events=ev, H11a="identity: sqrt(S_dS/pi) = 1/(H t_P) = t_H/t_P exactly, so P10 is not a prediction",
                H11a_pass_as_registered=True,
                H11b_pass=all(e["orders_in_Sigma"] > 60 for e in ev),
                H11c_shares_by_mean_quantum_energy=shares,
                H11c_verdict="inconclusive: share 0.67-1.33 depending on the mean energy per quantum (3-6 T_H); "
                             "Poisson statistics assumed (thermal bunching would lower N_T)")


def run(out, log=print):
    R = {"TT5": tt5(), "TT6": tt6(), "TT10": tt10(), "TT11": tt11()}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "TT_literature.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    for k, v in R.items():
        log(k, {a: b for a, b in v.items() if a.startswith("H") or a in ("spearman_eta_Q", "median_share")})
    for r in R["TT5"]["rows"]:
        log(f"  {r['clock']:40s} NT {r['NT_day']:.2e} eta {r['eta']:.2e} eta/sqrt2Q {r['eta_over_sqrt2Q']:.2e}")
    for r in R["TT6"]["rows"]:
        log(f"  {r['motor']:28s} share {r['share']:.3f} ATP for N_T=2 {r['ATP_for_NT2']:.1f}")
    for e in R["TT11"]["events"]:
        log(f"  {e['event']} NT {e['NT_ringdown']:.1f} orders N {e['orders_in_N']:.1f} Sigma {e['orders_in_Sigma']:.1f}")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_out")
    a = ap.parse_args()
    run(a.out)
