"""Figures and generated numbers for the paper 'Does motion make time?' (study T3).

`nprime origin-paper --results docs/results/T3_origin_of_time.json --series origin/series.npz
 --out docs/paper/origin-of-time` writes figs/o1..o4 (PDF + PNG) and numbers.tex.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .paper_quantity import BLUE, ORANGE, GREEN, PURPLE, RED, INK, GREY, _style, _save


def fig1(R, S, out, plt):
    """Order without a clock: motion recovers a line (gas) or a loop (periodic); entropy only orients."""
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    rec = S["gas_rec"]
    n = len(rec)
    a = ax[0]
    a.plot(np.arange(n), rec, ".", ms=1.5, color=BLUE, label="re-ordered by motion alone")
    a.plot(np.arange(n), np.argsort(np.argsort(S["gas_ent"], kind="stable")), ".", ms=1.2, color=ORANGE, alpha=.6,
           label="ranked by entropy alone")
    a.set_xlabel("true instant"); a.set_ylabel("recovered position")
    a.set_title("(a) relaxing gas, shuffled snapshots", fontsize=8, loc="left")
    a.legend(loc="lower right", fontsize=6.3, markerscale=5)
    b = ax[1]
    e = S["gas_ent"]
    b.plot(np.arange(n), e, color=ORANGE)
    b.axvline(R["O1"]["gas"]["equilibrium_step"], color=GREY, ls="--", lw=1)
    b.axhline(R["O1"]["gas"]["S_max"], color=GREY, ls=":", lw=1)
    b.set_xlabel("true instant"); b.set_ylabel("coarse entropy (nats)")
    b.set_title("(b) entropy stops ordering at equilibrium", fontsize=8, loc="left")
    c = ax[2]
    pr = S["per_rec"]
    m = len(pr)
    th = 2 * np.pi * np.arange(m) / m
    c.plot(0.8 * np.cos(th), 0.8 * np.sin(th), color="#dddddd", lw=4)
    c.scatter(np.cos(2 * np.pi * pr / m) * (1 + 0.15 * np.arange(m) / m), np.sin(2 * np.pi * pr / m) * (1 + 0.15 * np.arange(m) / m),
              c=np.arange(m), cmap="viridis", s=2)
    c.set_aspect("equal"); c.set_xticks([]); c.set_yticks([]); c.grid(False)
    c.set_title("(c) periodic motion: a loop, no ends", fontsize=8, loc="left")
    fig.tight_layout()
    _save(fig, out, "o1_order")
    plt.close(fig)


def fig2(R, S, out, plt):
    """Janus point: size I(t) convex with one minimum; complexity grows away on both sides; Jacobi time."""
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    t, I, CS = S["t"], S["I"], S["CS"]
    tJ = R["O3"]["t_janus"]
    a = ax[0]
    a.plot(t, I, color=BLUE)
    a.axvline(tJ, color=GREY, ls="--", lw=1)
    a.set_xlabel("Newtonian parameter t"); a.set_ylabel(r"size $I=\sum m r^2$")
    a.set_yscale("log")
    a.set_title("(a) one minimum: the Janus point", fontsize=8, loc="left")
    b = ax[1]
    b.plot(t, CS, color=ORANGE, lw=1.2)
    b.axvline(tJ, color=GREY, ls="--", lw=1)
    b.annotate("", xy=(t[0] * .8, CS.max() * .95), xytext=(tJ - .5, CS.max() * .95), arrowprops=dict(arrowstyle="->", color=INK))
    b.annotate("", xy=(t[-1] * .8, CS.max() * .95), xytext=(tJ + .5, CS.max() * .95), arrowprops=dict(arrowstyle="->", color=INK))
    b.text(tJ, CS.max() * 1.0, "arrow ← | → arrow", ha="center", fontsize=6.5)
    b.set_xlabel("Newtonian parameter t"); b.set_ylabel(r"shape complexity $C_S$")
    b.set_title("(b) structure grows both ways", fontsize=8, loc="left")
    c = ax[2]
    tj, tr = S["tj"], S["true"]
    c.plot(tr, tr, color="#dddddd", lw=5)
    c.plot(tr, tj, color=GREEN, lw=1.2, label="from configurations only")
    c.set_xlabel("true elapsed time"); c.set_ylabel("ephemeris (Jacobi) time")
    c.text(0.05, 0.85, f"max error {R['O2']['max_rel_error']:.1e}", transform=c.transAxes, fontsize=7)
    c.set_title("(c) duration from change", fontsize=8, loc="left")
    fig.tight_layout()
    _save(fig, out, "o2_janus")
    plt.close(fig)


def fig3(R, S, out, plt):
    """Local vs global time counts."""
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    rows = R["O5"]["rows"]
    M = [r["M"] for r in rows]
    a = ax[0]
    a.plot(M, [r["NT_product"] for r in rows], "s--", color=GREY, ms=3.5, label="product of local counts")
    a.plot(M, [r["NT_global"] for r in rows], "o-", color=BLUE, ms=4, label="global count (exact)")
    a.plot(M, [r["NT_local"] for r in rows], "^-", color=ORANGE, ms=3.5, label="one local clock")
    a.axhline(rows[0]["NT_max"], color=RED, ls=":", lw=1, label="number of instants N+1")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1, 1e25)
    a.set_xlabel("number of local record clocks M"); a.set_ylabel(r"$N_T$")
    a.legend(fontsize=6.2, loc="upper left")
    a.set_title("(a) entropy adds, time agrees", fontsize=8, loc="left")
    b = ax[1]
    obs = R["O6"]["observers"]
    for (k, col) in zip(sorted(obs, key=int), [ORANGE, GREEN, BLUE]):
        y = S[f"obs{k}"]
        b.plot(np.arange(len(y)), y, color=col, lw=1.3, label=f"observer with {obs[k]['cells']} cells")
        b.axhline(obs[k]["S_max"], color=col, ls=":", lw=.8)
    b.set_xlabel("step"); b.set_ylabel("entropy the observer assigns (nats)")
    b.legend(fontsize=6.3, loc="lower right")
    b.set_title("(b) one gas, three entropies, one arrow", fontsize=8, loc="left")
    fig.tight_layout()
    _save(fig, out, "o3_local_global")
    plt.close(fig)


def fig4(R, out, plt):
    """Schematic: three readings of the Big Bang. Entropy (vertical) against the motion parameter."""
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    x = np.linspace(-3, 3, 400)
    panels = [("(a) H1: one-way through", 1.5 + 0.5 * x, "Big Bang is not a minimum:\nconflicts with the low-entropy start"),
              ("(b) past hypothesis: a start", np.where(x < 0, np.nan, 0.2 + 0.6 * x), "entropic time starts here;\nno record of a 'before'"),
              ("(c) H2: Janus point", 0.2 + 0.6 * np.abs(x), "motion continues through;\ntime runs away on both sides")]
    for a, (title, y, note) in zip(ax, panels):
        a.plot(x, y, color=BLUE)
        a.axvline(0, color=GREY, ls="--", lw=1)
        a.set_title(title, fontsize=8, loc="left")
        a.set_xticks([0]); a.set_xticklabels(["Big Bang"])
        a.set_xlabel(note, fontsize=6.4)
        a.set_ylim(0, 2.6); a.set_xlim(-3, 3)
    ax[0].set_ylabel("entropy (arbitrary)")
    fig.tight_layout()
    _save(fig, out, "o4_readings")
    plt.close(fig)


def numbers(R):
    g = R["O1"]["gas"]; p = R["O1"]["periodic"]; d = R["O2"]; j = R["O3"]; e = j["ensemble"]
    o5 = R["O5"]; o6 = R["O6"]
    rows = {r["M"]: r for r in o5["rows"]}
    obs = o6["observers"]
    mac = {
        "GasK": g["K"], "GasSnaps": g["snapshots"], "GasTauMotion": f"{g['tau_motion']:.3f}",
        "GasTauEnt": f"{g['tau_entropy_only']:.2f}", "GasTauEntLate": f"{g['tau_entropy_only_after_equilibrium']:+.3f}",
        "GasClosure": f"{g['closure']:.0f}", "PerClosure": f"{p['closure']:.2f}", "PerTauLine": f"{p['tau_line']:.2f}",
        "PerTauLoop": f"{p['tau_loop']:.3f}", "PerOsc": p["oscillators"], "PerSnaps": p["snapshots"],
        "JacErr": f"{d['max_rel_error']:.1e}".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}",
        "JacSamples": d["samples"], "EDrift": f"{d['energy_drift']:.0e}".replace("e-0", r"\times10^{-") + "}",
        "LJerr": f"{j['lagrange_jacobi_median_rel_err']:.0e}".replace("e-0", r"\times10^{-") + "}",
        "CSJanus": f"{j['CS_janus']:.2f}", "CSPast": f"{j['CS_ends'][0]:.2f}", "CSFut": f"{j['CS_ends'][1]:.2f}",
        "SerTau": f"{j['seriation_tau']:.3f}", "JanusLocErr": f"{j['janus_located_from_shuffled_error']:.3f}",
        "EnsRuns": e["runs"], "EnsBoth": e["both_sides_grow"], "EnsInterior": e["interior_minimum"],
        "EnsGrowPast": f"{e['median_growth_past']:.2f}", "EnsGrowFut": f"{e['median_growth_future']:.2f}",
        "EnsPairsJ": f"{e['bound_pairs_janus_median']:.0f}", "EnsPairsEnds": f"{e['bound_pairs_ends_median']:.0f}",
        "LGN": o5["N"], "LGp": o5["p"], "LGlocal": f"{rows[1]['NT_local']:.2f}",
        "LGglobalSixtyFour": f"{rows[64]['NT_global']:.0f}", "LGprodSixtyFour": f"{rows[64]['NT_product']:.1e}".replace("e+", r"\times10^{") + "}",
        "LGglobalEight": f"{rows[8]['NT_global']:.1f}", "LGprodEight": f"{rows[8]['NT_product']:.2e}".replace("e+0", r"\times10^{").replace("e+", r"\times10^{") + "}",
        "MCnt": f"{o5['mc_check']['NT_mc']:.3f}", "MCex": f"{o5['mc_check']['NT_exact']:.3f}",
        "BellChi": f"{o5['bell']['holevo_global']:.4f}", "BellLocal": f"{o5['bell']['max_change_local_state']:.0e}".replace("e-", r"\times10^{-") + "}",
        "ObsTwo": f"{obs['2']['dS']:.2f}", "ObsFour": f"{obs['4']['dS']:.2f}", "ObsSixteen": f"{obs['16']['dS']:.2f}",
        "GravPerM": f"{o6['gravity']['frac_rate_per_m']:.3e}".replace("e-", r"\times10^{-") + "}",
        "SnowSmax": f"{R['O4']['S_now_over_S_max']:.1e}".replace("e-", r"\times10^{-") + "}",
        "PlanckTicks": f"{R['O4']['planck_times_since_BB']:.1e}".replace("e+", r"\times10^{") + "}",
    }
    lines = ["% generated by nprime origin-paper; do not edit"]
    for k, v in mac.items():
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def make(results, series, out):
    plt = _style()
    R = json.load(open(results))
    S = dict(np.load(series))
    os.makedirs(out, exist_ok=True)
    fig1(R, S, out, plt); fig2(R, S, out, plt); fig3(R, S, out, plt); fig4(R, out, plt)
    with open(os.path.join(out, "numbers.tex"), "w") as fh:
        fh.write(numbers(R))
    return f"wrote figures and numbers.tex to {out}"
