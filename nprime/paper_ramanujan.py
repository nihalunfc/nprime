"""Numbers, tables and figures for the paper in docs/paper/ramanujan-open/, from the JSON written by
``nprime ramanujan-open``. Usage: ``nprime ramanujan-paper --results docs/results/R7_ramanujan_open.json``."""
from __future__ import annotations

import json
import math
import os


def run(results, outdir):
    d = json.load(open(results))
    os.makedirs(os.path.join(outdir, "figs"), exist_ok=True)
    t, L, r, b, p = d["tau"], d["L_delta"], d["robin"], d["brocard"], d["parity"]
    num = {
        "tauN": f"{t['N']:,}".replace(",", "{,}"),
        "tauNP": f"{t['n_primes']:,}".replace(",", "{,}"),
        "stks": f"{t['sato_tate_ks_p']:.2f}",
        "unifks": f"{t['tau_mod_p_uniform_ks_p']:.2f}",
        "lehmerexp": "3\\times10^{-111}",
        "nonordexp": f"{t['nonord_expected_7_to_1e10']:.2f}",
        "nextnonord": f"{t['next_nonordinary_log10_expected']:.1f}",
        "LT": str(L["T"]), "Lzeros": str(L["zeros_found"]), "Lsmooth": f"{L['smooth_count']:.2f}", "LS": f"{L['S_T']:.2f}",
        "Lfirst": f"{L['first_zeros'][0]:.8f}",
        "robindigits": f"{r['largest_log10_n']:.3g}".replace("e+0", "\\times10^{") + "}",
        "ramC": f"{r['ramanujan_constant']:.6f}", "ramlast": f"{r['ram_last']:.4f}", "rammin": f"{r['ram_min_beyond_1e1000']:.4f}",
        "brocN": "10^{9}", "brocsurv": str(b["survivors"][-1]), "brockill": str(list(b["second_stage"].values())[0]),
        "parN": f"{p['N']:,}".replace(",", "{,}"), "parodd": f"{p['odd_share'][str(p['N'])]:.6f}",
        "parchi": f"{p['runs_chi2_12bins']:.1f}", "parworst": f"{p['worst_progression']['share']:.4f}",
        "parworstam": f"{p['worst_progression']['a']} \\bmod {p['worst_progression']['m']}",
    }
    with open(os.path.join(outdir, "numbers.tex"), "w") as fh:
        for k, v in num.items():
            fh.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
    # tables
    rows = ["\\begin{tabular}{rrrr}\\toprule $\\ell$ & observed & $\\ell/(\\ell^2-1)$ & $z$\\\\\\midrule"]
    for l, c in t["chebotarev"].items():
        rows.append(f"{l} & {c['observed']:.5f} & {c['predicted']:.5f} & {c['z']:+.2f}\\\\")
    rows.append("\\bottomrule\\end{tabular}")
    open(os.path.join(outdir, "table_cheb.tex"), "w").write("\n".join(rows))
    rows = ["\\begin{tabular}{rrr}\\toprule $c$ & observed & model $\\frac{2c}{\\pi}\\sum 1/p$\\\\\\midrule"]
    for w in t["atkin_serre_sweep"]:
        rows.append(f"{w['c']:g} & {w['observed']} & {w['predicted']:.2f}\\\\")
    rows.append("\\bottomrule\\end{tabular}")
    open(os.path.join(outdir, "table_as.tex"), "w").write("\n".join(rows))
    rows = ["\\begin{tabular}{rrr}\\toprule largest prime & digits of $n$ & $(e^\\gamma\\log\\log n-\\sigma(n)/n)\\sqrt{\\log n}$\\\\\\midrule"]
    sel = r["rows"][4::3]
    if sel[-1] is not r["rows"][-1] and sel[-1] != r["rows"][-1]:
        sel = sel + [r["rows"][-1]]
    for w in sel:
        rows.append(f"{w['largest_prime']:,} & {w['log10_n']:,.0f} & {w['ram']:.4f}\\\\".replace(",", "{,}"))
    rows.append("\\bottomrule\\end{tabular}")
    open(os.path.join(outdir, "table_robin.tex"), "w").write("\n".join(rows))
    # figures (light, print)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Serif"})
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    cs = [w["c"] for w in t["atkin_serre_sweep"]]
    ax.loglog(cs, [w["predicted"] for w in t["atkin_serre_sweep"]], "s--", color="0.4", label="Sato–Tate random model")
    obs = [w["observed"] for w in t["atkin_serre_sweep"]]
    ax.loglog([c for c, o in zip(cs, obs) if o > 0], [o for o in obs if o > 0], "o-", color="C1", label="observed")
    ax.set_xlabel("$c$")
    ax.set_ylabel(r"#$\{50<p\leq N: |\tau(p)|<c\,p^{9/2}\}$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figs", "atkin_serre.pdf"))
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    rr = [w for w in r["rows"] if w["log10_n"] > 5]
    ax.semilogx([w["log10_n"] for w in rr], [w["ram"] for w in rr], color="C2", label="colossally abundant $n$")
    ax.axhline(r["ramanujan_constant"], color="C1", ls="--", label=f"Ramanujan's constant {r['ramanujan_constant']:.4f}")
    ax.set_xlabel(r"$\log_{10} n$")
    ax.set_ylabel(r"$(e^\gamma\log\log n-\sigma(n)/n)\sqrt{\log n}$")
    ax.set_ylim(1.2, 1.8)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figs", "robin.pdf"))
    plt.close(fig)
    return num
