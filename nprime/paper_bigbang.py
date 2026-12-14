"""numbers.tex and figures for the BB1 paper (docs/paper/bigbang)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import bigbang as B
from . import bigbang_figs as F


def _sci(x, d=1):
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10**e
    return f"{m:.{d}f}\\times10^{{{e}}}"


def _pm(v, s, d=1):
    e = int(math.floor(math.log10(max(abs(v), abs(s)))))
    return f"({v / 10**e:.{d}f}\\pm{s / 10**e:.{d}f})\\times10^{{{e}}}"


def numbers(R, chains):
    t = R["time_count"]
    N = {}
    N["NTpast"] = _sci(t["Planck temperature"]["N_T_counter"], 2)
    N["NTfut"] = _sci(t["future_counter"]["N_T_counter"], 2)
    N["NTrecshare"] = f"{100 * t['share_before_recombination']:.2f}\\%"
    N["NTpastfrac"] = f"{100 * t['past_fraction_of_all_time']:.0f}\\%"
    N["Planckticks"] = f"{t['planck_ticks_since_BB_log10']:.1f}"
    N["recordcap"] = f"{t['record_cap_today_log10']:.1f}"
    N["SdSlog"] = f"{t['S_dS_log10']:.1f}"
    N["SdS"] = _sci(t["S_dS_final_kB"], 1)
    N["ScmbH"] = _sci(t["S_cmb_hubble_volume_kB"], 1)
    keys = {"BAO+CMB": "BC", "BAO+CMB+Pantheon+": "PP", "BAO+CMB+DESY5": "DES"}
    for c, k in keys.items():
        N[f"Ttwo{k}"] = f"{R['T2']['per_combo'][c]['dchi2']:.1f}"
        N[f"Tone{k}".replace("Tone", "ToneP")] = f"{R['T1'][c]['P_any']:.3f}"
        N[f"erde{k}"] = f"{R['fits'][c]['erde']['dchi2_vs_lcdm']:+.2f}"
    ch = dict(np.load(chains))
    a = np.exp(np.linspace(-0.02, 0, 3))
    wlo, eps95, rate = [], [], []
    for c, k in keys.items():
        x = ch[f"{c}|erde"]
        w0 = np.array([B.w_de("erde", p, a)[0][-1] for p in x[::10]])
        wlo.append(np.percentile(w0, 97.5))
        eps95.append(np.percentile(x[:, 4], 95))
        N[f"erdeeps{k}"] = f"{np.percentile(x[:, 4], 95):.2f}"
    N["erdewhi"] = f"{max(wlo):.3f}"
    N["erderate"] = f"{3 * (1 + max(wlo)):.3f}"
    f = R["fits"]["BAO+CMB+DESY5"]["w0wa"]["post"]
    N["wzeroDES"] = f"{f['w0']['median']:.3f}\\pm{f['w0']['sd']:.3f}"
    N["waDES"] = f"{f['wa']['median']:.2f}\\pm{f['wa']['sd']:.2f}"
    r = R["T4_rar"]
    N["azerofit"] = _pm(r["mcgaugh"]["a0"], r["mcgaugh"]["a0_err_stat"], 3)
    N["azeroratioPl"] = f"{r['checks']['cH0/2pi (H0=67.4)']['ratio']:.2f}"
    N["azeroratioSH"] = f"{r['checks']['cH0/2pi (H0=73.0)']['ratio']:.2f}"
    N["verlinderatio"] = f"{r['checks']['cH0/6 (H0=67.4)']['ratio']:.2f}"
    p = R["T5_peaks"]
    N["Tfive"] = f"{p['dchi2']:,.0f}".replace(",", "{,}")
    N["TfiveNC"] = f"{p['no_cdm']['chi2']:,.0f}".replace(",", "{,}")
    N["TfiveLC"] = f"{p['lcdm']['chi2']:.0f}"
    N["Tfivebins"] = f"{p['n_bins']}"
    fi = R["T6_firas"]
    N["firasmu"] = _pm(fi["mu"], fi["mu_err"], 1)
    N["firasy"] = _pm(fi["y"], fi["y_err"], 1)
    N["firasT"] = f"{fi['T_cmb']:.5f}"
    N["firasdE"] = _sci(max(fi["dE_over_E_mu_95"], fi["dE_over_E_y_95"]), 1)
    N["firasdS"] = _sci(fi["dS_over_S_95"], 1)
    return "\n".join(f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}" for k, v in N.items()) + "\n"


def make(results, chains, out="docs/paper/bigbang"):
    out = Path(out)
    R = json.loads(Path(results).read_text())
    (out / "numbers.tex").write_text(numbers(R, chains))
    return F.make(results, chains, out / "figs")
