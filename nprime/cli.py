"""Command line: ``nprime <command>``.

  nprime count 1e10                      exact pi(x), segmented sieve
  nprime ceiling-check sub.json          time-count ceiling challenge: check a submitted Markov process
  nprime verify --upto 1e10              check pi(10^k) against published values
  nprime store build data/primes --upto 1e9    write the gap-byte store
  nprime render ulam --size 4096 --out ulam.png [--overlay euler]
  nprime wallpaper polar --preset iphone --out wall.png
  nprime animate polar-zoom --out polar.mp4   (or .gif / .webm)
  nprime score                           formula fault-analysis table
  nprime atlas --out atlas/              rebuild every phase-1 figure + results
  nprime atlas2 --out atlas/ --upto 1e12 phase 2a statistics (twins, record gaps, races, Goldbach)
  nprime atlas3 --out atlas/ --upto 1e13 phase 2b: past 10^12 (full pass, exact pi to 10^16, windows to 10^18)
  nprime candidates --out candidates/  phase 5: N Prime's own candidate equations (N1-N4)
  nprime cern-more --figs DIR           study CM: twelve more CERN open-data tests (HEPData + CMS CSV + PDG)
  nprime primes-dead --out pd/           study PD: the primes as a DEAD system (sieve depth, one nat, retrodiction)
  nprime emergence --out emergence/      at what group size does a collective appear (percolation, sync, cascades, Erdos-Kac)
  nprime physclocks --out pc1/           study PC1: time count in physical systems with known dissipation (colloid, GNSS clocks)
  nprime altermagnet --out am1/           study AM1: altermagnets as emergent clocks (one nat, split bands, chiral magnons)
  nprime emergence-theory --out g1/      study G1: general theory of emergence (one nat beyond the parts, hierarchies)
  nprime emergence-hierarchy --out g2/   study G3: hierarchy theorem, oscillator threshold, level budget, mouse brain
  nprime brain-onset --cache DIR         study G4: does brain-wide order switch on abruptly under anaesthesia?
  nprime sleep-time --cache D --g4cache D  study G5: emergence in sleep, and the brain's time count
  nprime ai-onset train|bigbench|pythia  study AI1: do AI abilities switch on at one nat? (needs torch for train)
  nprime sleep-emergence --cache D [--g5cache D]  study SE1: sleep across thalamus/neocortex, cells to tissue
  nprime archives --cache D --out D        study K2: the records law in ice cores (independent layer counts)
  nprime geo-fetch --cache DIR           study GE1 data: PERSIANN-CDR rainfall + VIIRS nightly night lights (public AWS)
  nprime monsoon --cache DIR             study GE1 part M: is the Indian monsoon emergent (one nat, onset, entropy, N_T)?
  nprime citylights --cache DIR          study GE1 part U: when does a town become a city (night-light coherence)?
  nprime emergent-gravity --out g2/      study G2: does gravity pass the emergence test (tensor networks, SYK, causal sets, RG)
  nprime gravity-onset --out g4/         study G2b: where geometry really switches on (quenched and hyperbolic tensor networks)
  nprime onset --out onset/              study S1: learning onset in deep sparse networks (light-cone law)
  nprime nature --out nature/            phase 7A: primes from natural systems (cicadas, clocks, waves, crystals, spectra) + N6
  nprime primeuses --out uses/           phase 7B: where primes do physical work (Ramanujan networks, neural wiring, diffusers, telescopes)
  nprime shapes --out shapes/           phase 7E: physical meaning of unusual shapes (tilings, E8, Leech, polytopes, knots, exotic spheres)
  nprime practical --out practical/      phase 7D: N6 in real systems (4G/5G ZC lengths, radar, sonar, codes, diffusers)
  nprime lehmer --out lehmer/            Lehmer's totient problem: cyclic-set bounds on omega(n), Carmichael near misses, heuristic models
  nprime opn --out opn/                  odd perfect numbers: near-misses, spoofs, abundancy near 2 (OP1-OP7)
  nprime resist --out resist/            phase 7C: why the primes resist a single useful formula (r01-r11)
  nprime gallery --out gallery/          the explained gallery: labelled, colour-coded figures for the website
  nprime emergence-real --cache DIR --out emergence_real/   test the onset rule on real data (fireflies, neurons)
  nprime turing --out turing/            Turing robustness: random-kinetics atlas, noisy onset size, spectral law
  nprime etime --out etime/              study T1b: emergence of entropy-based time (cavity model)
  nprime etime-paper                     figures for the T1b paper (docs/paper/entropic-time/figs)
  nprime rtime --out rtime/              study T1c: record time and Loschmidt's paradox
  nprime chakravala --out chakravala/    phase 7E: chakravala vs continued fractions, log2(phi) law, Bhaskara midpoint
  nprime gapentropy --out gapentropy/    study T1c: entropy deficit of prime gaps (limit D, three-point model, windows to 10^30)
  nprime harish --out harish/            phase 7H: Harish-Chandra/Selberg, exact prime geodesics of PSL(2,Z), explicit formula, bias
  nprime gapentropy-paper                figures/tables for the T1c paper (docs/paper/gap-entropy)
  nprime gaprate                         T1c v1.1: rate of approach to D (constants + exact-model check, ~20 s)
  nprime rzeros --out rzeros/            study Z2: entropy and fine statistics of Riemann zero spacings, 10^4..10^13
  nprime rzeros-paper                    figures/tables for the Z2 paper (docs/paper/zero-entropy)
  nprime zeroclock --out zeroclock/      study Z3: the Riemann zeros as a clock (time count N_T vs primes and GUE)
  nprime navier --out navier/            Navier-Stokes blow-up probe (1D CLM family, Hou-Luo wall model, 3D Taylor-Green)
  nprime pillai --out pillai/            study P8: Pillai's conjecture with data (census, counting law, gaps, occupancy)
  nprime abc --out abc/                  study ABC1: the abc conjecture three ways (exhaustive hits to 1e9, local models, Hall/Pillai)
  nprime bosesaha --out bosesaha/        study B1: Bose condensation of prime factors into 2, Saha ladder, Fermi sea, NIST tests
  nprime erdos --out erdos/              open Erdős problems #375 #458 #677 #850 by exhaustive computation (--quick for CI)
  nprime legendre --out legendre/        study L1: Legendre, Oppermann, Andrica by three routes (data, models, theorems)
  nprime legendre-paper --data DIR       figures and numbers for the L1 paper (docs/paper/legendre)
  nprime mersenne --out mersenne/        study U1: Mersenne and Fermat prime heuristics tested (M1-M6, F1-F2)
  nprime collatz --out collatz/          study C: Collatz (3x+1) as an emergent system: theta family, tree, entropy
  nprime clay --out clay/ [--part bsd|sat|ym|hodge]   Clay problems with data: BSD (Cremona tables), P vs NP (3-SAT), Yang-Mills (lattice), Hodge
  nprime hodge --out hodge/              study H1: Hodge classes on Fermat varieties, K3s, CM abelian varieties (Clay track)
  nprime arrow --out arrow/              study T1: time, entropy, structure and observation (12 experiments)
  nprime anomaly --out DIR               study A1: pre-registered search for deviations from Hardy-Littlewood (16 windows to 3e18)
  nprime anomaly-paper --data DIR        figures/tables for the A1 paper (docs/paper/anomaly)
  nprime maxgaps --work DIR              study M1: maximal prime gaps and Cramer's conjecture (records to 1e20, 14 fresh windows)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import os
import sys
import time


def _num(s):
    return int(float(s))


def _first(doc):
    t = " ".join((doc or "").split()).split("``")[0]
    return (t[:92] + "…") if len(t) > 93 else t.rstrip(". ")


STILLS = ["ulam", "sacks", "polar", "hex", "wheel", "density", "gaussian", "twins"]
MOVIES = ["polar-zoom", "sacks-grow", "ulam-grow", "explicit"]


def main(argv=None):
    import sys as _sys
    _argv = list(_sys.argv[1:] if argv is None else argv)
    if _argv[:1] == ["ceiling-check"]:  # challenge checker: own argument parser
        from .ceiling_check import main as _cc
        raise SystemExit(_cc(_argv[1:]))
    ap = argparse.ArgumentParser(prog="nprime", description="N Prime: a visual atlas of the primes")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # study CM: twelve more CERN open-data tests (own block, top of the list, to avoid merge conflicts)
    cmx = sub.add_parser("cern-more", help="study CM: twelve more CERN open-data tests (entropy of hadronisation, HBT, onset, hadron spectrum, Benford, Higgs)")
    cmx.add_argument("--cache", default="data/cern_more", help="download cache (git-ignored)")
    cmx.add_argument("--out", default="docs/results")
    cmx.add_argument("--figs", default=None, help="also write figures cm01-cm08 here")
    # study Y1 (registered first to keep merges with other studies conflict-free)
    ym = sub.add_parser("yangmills", help="study Y1: SU(2) lattice Yang-Mills, mass gap, string tension, deconfinement onset")
    ym.add_argument("--cache", default="ym_cache", help="where raw Monte Carlo files go (never commit them)")
    ym.add_argument("--out", default="yangmills")
    ym.add_argument("--quick", action="store_true", help="tiny lattices, ~30 s (CI check, not physics)")
    ym.add_argument("--analyse-only", action="store_true", help="skip the Monte Carlo, analyse what is in --cache")
    # study Q1, flagship paper (registered near the top to keep merges with other studies conflict-free)
    qt = sub.add_parser("quantity", help="study Q1: the quantity of time (distinguishable instants), emergence onset as one nat, primes as a clock")
    qt.add_argument("--out", default="quantity")
    qt.add_argument("--quick", action="store_true", help="small sizes, about 1 minute (CI check)")
    q2 = sub.add_parser("time-second-law", help="study Q1b: a second law for the quantity of time (theorem checks, counterexamples, figures)")
    q2.add_argument("--out", default="second_law")
    q2.add_argument("--quick", action="store_true", help="small sizes, about 15 s (CI check)")
    q2.add_argument("--paper", default=None, help="also copy figures and numbers_second_law.tex into this paper directory")
    qp = sub.add_parser("quantity-paper", help="figures, numbers.tex and table.tex for the Q1 paper from its results.json")
    qp.add_argument("--results", default="docs/results/Q1_quantity_of_time.json")
    qp.add_argument("--out", default="docs/paper/quantity-of-time")
    ip = sub.add_parser("instant-price", help="study Q1c: the entropy price of each distinguishable instant (frontier, optimal clocks, Landauer reset)")
    ip.add_argument("--out", default="instant_price")
    ip.add_argument("--quick", action="store_true", help="small grids (CI check)")
    ip.add_argument("--paper", default=None, help="also write price_numbers.tex and figs/fig7_making.pdf into this paper folder")
    me = sub.add_parser("maxent-primes", help="study ME1: are the primes a lowest-entropy structure? primes vs maximum-entropy sieve sequences")
    me.add_argument("--out", default="maxent_primes")
    me.add_argument("--quick", action="store_true")
    qc = sub.add_parser("clocks", help="study Q1 experiment: quantity of time in real clocks (caesium, GPS, quartz) and kinesin-1 MINFLUX data vs the TUR ceiling")
    qc.add_argument("--out", default="clocks")
    qc.add_argument("--quick", action="store_true", help="fewer bootstrap samples")
    qc.add_argument("--skip-kinesin", action="store_true", help="clocks only (no Zenodo download)")
    pc = sub.add_parser("physclocks", help="study PC1: time count in physical systems with known dissipation (colloid in optical force fields, GNSS atomic clocks) vs the TUR, price and arrow predictions")
    pc.add_argument("--out", default="physclocks")
    pc.add_argument("--quick", action="store_true", help="skip GNSS station clocks")
    pc.add_argument("--figs", default=None, help="also write the figures into this folder")
    ce = sub.add_parser("cern", help="study CE1: one-nat onset of flow/strangeness, time count, entropy, CP arrow, decay clocks, number control in CERN open data (ALICE, LHCb, HEPData, PDG)")
    ce.add_argument("--out", default="cern")
    ce.add_argument("--sum", default=None, help="folder of per-file AO2D summaries (nprime.cern_aod); without it only HEPData/PDG/LHCb parts run")
    ce.add_argument("--lhcb", default=None, help="folder holding B2HHH_MagnetUp/Down.root (CERN Open Data record 4900)")
    ce.add_argument("--figs", default=None, help="also write the figures into this folder")
    pcs = sub.add_parser("pulsars", help="study PSR1: pulsars as natural clocks (NANOGrav 9-yr MSPs, Vela, J0007+7303; needs pip install pint-pulsar)")
    pcs.add_argument("--out", default="pulsars")
    pcs.add_argument("--limit", type=int, default=None, help="only the first N MSPs (pipeline check)")
    qq = sub.add_parser("qclock", help="study Q1c: quantity of time for quantum clocks (ceiling, ideal clock, Page-Wootters deficit)")
    qq.add_argument("--out", default="qclock")
    qq.add_argument("--quick", action="store_true", help="small sizes (CI check)")
    qs = sub.add_parser("qsquare", help="study Q1d: why the ideal quantum clock squares the prime constant (subentropy, optimal phase reading, quantum price of an instant)")
    qs.add_argument("--out", default="qsquare")
    qs.add_argument("--quick", action="store_true", help="small sizes (CI check)")
    qs.add_argument("--paper", default=None, help="write qsquare_numbers.tex and figs/fig_qsquare into this paper dir")
    zc = sub.add_parser("zeroclock", help="study Z3: time count of the Riemann zeros as a clock vs primes e^(gamma-1) and GUE/CUE(N_eff)")
    zc.add_argument("--out", default="zeroclock")
    zc.add_argument("--quick", action="store_true", help="theory + Odlyzko tables only (~1 min)")
    zc.add_argument("--theory-only", action="store_true")
    zc.add_argument("--cache", default="data/zeros")
    pdp = sub.add_parser("primes-dead", help="study PD: the primes as a DEAD system (local sieving, global order, one-nat test, retrodiction)")
    pdp.add_argument("--out", default="primes_dead")
    pdp.add_argument("--quick", action="store_true")
    oc = sub.add_parser("optclock", help="study Q1 (optimal clock): are the primes the optimal clock? comparison sequences, time-entropy frontier, e^(gamma-1) universality")
    oc.add_argument("--out", default="optclock")
    oc.add_argument("--quick", action="store_true", help="small sizes, about 20 s (CI check)")
    op = sub.add_parser("optclock-paper", help="figure, optclock_numbers.tex and optclock_table.tex for the Q1 paper")
    op.add_argument("--results", default="docs/results/Q1_optimal_clock.json")
    op.add_argument("--out", default="docs/paper/quantity-of-time")
    pcl = sub.add_parser("primeclock", help="study Q1b: rate of the prime clock N_T/pi -> e^(gamma-1), bounds, whole history and windows")
    pcl.add_argument("--out", default="primeclock")
    pcl.add_argument("--quick", action="store_true")
    pcl.add_argument("--N", type=_num, default=None, help="whole-history limit (default 1e12; quick 1e8)")
    pcl.add_argument("--whole-json", default=None, help="reuse a saved whole-history pass")
    pck = sub.add_parser("primeclock-check", help="study Q1e: check the registered prime-clock forecasts at 1e12 and 1e13, rate toward e^(gamma-1)")
    pck.add_argument("--out", default="primeclock-check")
    pck.add_argument("--upto", type=_num, default=1e13, help="whole-history limit (1e13 ~2 h on 4 cores)")
    pck.add_argument("--whole", default=None, help="reuse a saved whole-history pass (JSON)")
    pcf = sub.add_parser("primeclock-paper", help="figure and numbers for the prime-clock rate section of the Q1 paper")
    pcf.add_argument("--results", default="docs/results/Q1b_prime_clock_rate.json")
    pcf.add_argument("--out", default="docs/paper/quantity-of-time")
    # study QU (quantum uncertainty, entropy, memory, light cone): section of the flagship paper
    qu = sub.add_parser("uncertainty", help="study QU: entropic uncertainty, quantum memory and the time count, N-qubit clocks, light cone")
    qu.add_argument("--out", default="uncertainty")
    qu.add_argument("--quick", action="store_true", help="small sizes, a few seconds (CI check)")
    qup = sub.add_parser("uncertainty-paper", help="figure 6 and numbers_uncertainty.tex for the flagship paper")
    qup.add_argument("--results", default="docs/results/QU_quantum_uncertainty.json")
    qup.add_argument("--out", default="docs/paper/quantity-of-time")
    ot = sub.add_parser("onset-theorem", help="study Q1 onset: the one-nat onset rule beyond Gaussian (Curie-Weiss limit, exp-family identity, first-order Potts)")
    ot.add_argument("--out", default="onset_theorem")
    ot.add_argument("--quick", action="store_true", help="small sizes, a few seconds (CI check)")
    op = sub.add_parser("onset-theorem-paper", help="figure 5 and numbers_onset.tex for the Q1 paper supplement")
    op.add_argument("--results", default="docs/results/Q1_onset_theorem.json")
    op.add_argument("--out", default="docs/paper/quantity-of-time")
    # study G5, the arrow of time level by level (G1 + G3 applied to the arrow)
    asg = sub.add_parser("arrow-stages", help="study G5: does the arrow of time emerge in stages? ledger, onsets, kinesin / E. coli / heartbeat data")
    asg.add_argument("--out", default="arrow-stages")
    asg.add_argument("--quick", action="store_true")
    asg.add_argument("--cache", default=None, help="download cache (PhysioNet nsr2db zip, Jun lab lineage files)")
    asp = sub.add_parser("arrow-stages-paper", help="figures and numbers.tex for the G5 paper from its results")
    asp.add_argument("--results", default="docs/results/G5_arrow_stages.json")
    asp.add_argument("--out", default="docs/paper/arrow-stages")
    # study OL, origin of life as a one-nat onset (RAF chemistry + quasispecies)
    olr = sub.add_parser("life-onset", help="study OL: is the origin of life a one-nat onset? RAF chemistry, error threshold, time count")
    olr.add_argument("--out", default="life-onset")
    olr.add_argument("--quick", action="store_true")
    olr.add_argument("--amend", default=None, help="first-run JSON: run the exploratory amendment E on top of it")
    olr.add_argument("--split", action="store_true", help="add the post-hoc before/after-ignition split to OUT/OL_life_onset.json")
    olp = sub.add_parser("life-onset-paper", help="figures and numbers.tex for the OL paper from its results")
    olp.add_argument("--results", default="docs/results/OL_life_onset.json")
    olp.add_argument("--out", default="docs/paper/life-onset")
    # study T3, origin of time (motion vs entropy), companion to Q1
    og = sub.add_parser("origin", help="study T3: does motion make time? order, duration, direction, Janus point, local vs global time")
    og.add_argument("--out", default="origin")
    og.add_argument("--quick", action="store_true", help="small sizes, a few seconds (CI check)")
    ogp = sub.add_parser("origin-paper", help="figures and numbers.tex for the T3 paper from its results")
    ogp.add_argument("--results", default="docs/results/T3_origin_of_time.json")
    ogp.add_argument("--series", default="origin/series.npz")
    ogp.add_argument("--out", default="docs/paper/origin-of-time")
    # study BH1, instants in black-hole evaporation
    bh = sub.add_parser("blackhole", help="study BH1: count the instants in exact Page-curve models of black-hole evaporation")
    bh.add_argument("--out", default="blackhole")
    bh.add_argument("--quick", action="store_true")
    bhp = sub.add_parser("blackhole-paper", help="figures and numbers.tex for the BH1 paper from its results")
    bhp.add_argument("--results", default="docs/results/BH1_blackhole.json")
    bhp.add_argument("--out", default="docs/paper/blackhole-instants")
    # study R1, relativity of entropy and the time count
    rl = sub.add_parser("relativity", help="study R1: how entropy and the time count N_T transform between observers (boosts, gravity, Unruh, horizons, memory)")
    rl.add_argument("--out", default="relativity")
    rl.add_argument("--quick", action="store_true", help="small sizes, under a minute (CI check)")
    rlp = sub.add_parser("relativity-paper", help="figures and numbers.tex for the R1 paper from its results")
    rlp.add_argument("--results", default="docs/results/R1_relativity.json")
    rlp.add_argument("--out", default="docs/paper/relativity-of-entropy")
    c = sub.add_parser("count", help="exact pi(x)")
    c.add_argument("x", type=_num)

    v = sub.add_parser("verify", help="verify pi(10^k) against published values")
    v.add_argument("--upto", type=_num, default=10**10)

    s = sub.add_parser("store", help="build or verify the gap-byte prime store")
    s.add_argument("action", choices=["build", "verify"])
    s.add_argument("path")
    s.add_argument("--upto", type=_num, default=10**9)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", required=True, help=".png, or .svg for a vector file")
    common.add_argument("--theme", default="night", choices=["night", "paper", "aurora"])
    common.add_argument("--academic", action="store_true", help="no visible watermark (metadata credit kept)")
    common.add_argument("--corner", default="auto", choices=["auto", "br", "bl", "tr", "tl"])
    common.add_argument("--n", type=_num, default=None, help="how many integers / radius (scene-specific)")
    common.add_argument("--overlay", default=None, help="formula key to overlay (euler, legendre, fung_ruby, euler79)")

    r = sub.add_parser("render", parents=[common], help="render a still")
    r.add_argument("scene", choices=STILLS)
    r.add_argument("--size", default="2048", help="N or WxH")

    w = sub.add_parser("wallpaper", parents=[common], help="render a still at a wallpaper preset")
    w.add_argument("scene", choices=STILLS)
    w.add_argument("--preset", default="4k", help="4k, 1440p, 1080p, ultrawide, macbook, 8k, iphone, android, ipad, square, instagram, or WxH")

    a = sub.add_parser("animate", parents=[common], help="render an animation (.gif, .mp4, .webm)")
    a.add_argument("scene", choices=MOVIES)
    a.add_argument("--size", default="1280")
    a.add_argument("--frames", type=int, default=240)
    a.add_argument("--fps", type=int, default=30)

    st = sub.add_parser("studio", help="local web studio: render scenes in a browser page and download PNG or SVG")
    st.add_argument("--port", type=int, default=8765)

    sub.add_parser("list", help="list scenes, animations, wallpaper presets, themes and overlays")

    pk = sub.add_parser("pack", help="render a ready-made pack of stills, wallpapers, GIFs and videos")
    pk.add_argument("--out", default="nprime-pack")
    pk.add_argument("--quick", action="store_true", help="small sizes, for a fast test")
    pk.add_argument("--theme", default="night", choices=["night", "paper", "aurora"])

    sub.add_parser("score", help="print the formula fault-analysis table")

    a2 = sub.add_parser("atlas2", help="phase 2a: twins, maximal gaps, races, Goldbach, Cramér-Granville to --upto")
    a2.add_argument("--out", default="atlas")
    a2.add_argument("--upto", type=_num, default=10**12)

    a3 = sub.add_parser("atlas3", help="phase 2b: full pass to --upto, Lucy pi(x) to 10^16, exact windows to 10^18")
    a3.add_argument("--out", default="atlas")
    a3.add_argument("--upto", type=_num, default=10**13)
    a3.add_argument("--work", default="work3", help="cache for the expensive passes (not for the repo)")

    at = sub.add_parser("atlas", help="rebuild all phase-1 figures and results")
    at.add_argument("--out", default="atlas")
    at.add_argument("--quick", action="store_true")

    ga = sub.add_parser("gallery", help="explained gallery: every web visual with labels, legends and region colours")
    ga.add_argument("--out", default="gallery")

    mf = sub.add_parser("manifolds", help="test whether prime gaps live on a low-dimensional manifold (M1-M6)")
    mf.add_argument("--out", default="manifolds")
    mf.add_argument("--quick", action="store_true")

    cs = sub.add_parser("constants", help="phase 6: constants and primes (proven links, formula search vs random baseline, maps)")
    cs.add_argument("--out", default="constants")
    cs.add_argument("--quick", action="store_true")
    cd = sub.add_parser("candidates", help="phase 5: N Prime's own candidate equations N1-N4, scored and visualised")
    cd.add_argument("--out", default="candidates")
    cd.add_argument("--quick", action="store_true")
    co = sub.add_parser("cosmo", help="study C1: fit LCDM/wCDM/w0wa/holographic/Tsallis/sign-switching models to Pantheon+, DESI DR2 BAO, Planck priors; horizon-entropy ledger")
    co.add_argument("--out", default="cosmo")
    co.add_argument("--quick", action="store_true", help="BAO+CMB only, short chains (no 33 MB download)")
    co.add_argument("--steps", type=int, default=None)
    co.add_argument("--figs-only", action="store_true", help="redo the entropy ledger and figures from saved results")
    bb = sub.add_parser("bigbang", help="study BB1: entropy-time account of the cosmos; pre-registered tests T1-T6 (horizon second law, NEC dark energy, erde, SPARC RAR, CMB peaks without dark matter, FIRAS)")
    bb.add_argument("--out", default="bigbang")
    bb.add_argument("--quick", action="store_true", help="skip the expansion fits; short CMB-peak search (CI)")
    bb.add_argument("--steps", type=int, default=None)
    bb.add_argument("--figs-only", action="store_true", help="redo the figures from saved results")
    co2 = sub.add_parser("cosmo-opt", help="study C2: the universe as an entropy optimisation (replicator / Fisher-Rao flow, Price test of q(z), entropy ledger, causal-entropic Lambda) from C1 chains")
    co2.add_argument("--chains", default=None, help="chains.npz written by nprime cosmo (omit with --quick)")
    co2.add_argument("--out", default="cosmo_opt")
    co2.add_argument("--quick", action="store_true", help="short BAO+CMB chains, no download (CI)")
    co2.add_argument("--no-figs", action="store_true")
    co2p = sub.add_parser("cosmo-opt-paper", help="vector figures for the C2 paper (docs/paper/entropy-optimisation)")
    co2p.add_argument("--results", default="cosmo_opt", help="folder written by nprime cosmo-opt")
    co2p.add_argument("--out", default="docs/paper/entropy-optimisation/figs")
    cp_ = sub.add_parser("cosmo-paper", help="vector figures and LaTeX tables for the C1 paper (docs/paper/cosmology)")
    cp_.add_argument("--results", default="docs/results/C1_cosmology.json")
    cp_.add_argument("--chains", default="cosmo/chains.npz", help="chains.npz written by nprime cosmo")
    cp_.add_argument("--out", default="docs/paper/cosmology/figs")
    sg = sub.add_parser("singularity", help="study S2: singularity structure, density vs order (entropy ladder, order deficit, NICER, GWTC-4 area law, EHT, BKL map, LQC bounce)")
    sg.add_argument("--out", default="singularity")
    sg.add_argument("--quick", action="store_true", help="fewer Bianchi IX trajectories and map eras (CI)")
    sg.add_argument("--paper", default=None, help="also write light vector figures for the paper here (docs/paper/singularity/figs)")
    et = sub.add_parser("etime", help="study T1b: entropy-based time in a cavity model (tests ET1-ET4, development D1-D6, analytic A1-A2, gas G1, many-body clock Q1)")
    et.add_argument("--out", default="etime")
    rt = sub.add_parser("rtime", help="study T1c: record time (records define time) and Loschmidt's paradox")
    rt.add_argument("--out", default="rtime")
    rp = sub.add_parser("rtime-paper", help="figures for the record-time paper")
    rp.add_argument("--out", default="docs/paper/record-time/figs")
    ep = sub.add_parser("etime-paper", help="figures for the entropy-based time paper (vector PDFs, journal style)")
    ep.add_argument("--out", default="docs/paper/entropic-time/figs")

    lg_ = sub.add_parser("legendre", help="study L1: Legendre/Oppermann/Andrica by exact data, sieve models and explicit theorems")
    lg_.add_argument("--out", default="legendre")
    lg_.add_argument("--quick", action="store_true")
    lg_.add_argument("--procs", type=int, default=4)
    lgp = sub.add_parser("legendre-paper", help="figures/numbers for the L1 paper")
    lgp.add_argument("--data", default="legendre")
    lgp.add_argument("--out", default="docs/paper/legendre")
    erd = sub.add_parser("erdos", help="Erdős problems 375 (Grimm), 458 (lcm jumps), 677 (block lcms), 850 (Erdős-Woods)")
    erd.add_argument("--out", default="erdos")
    erd.add_argument("--quick", action="store_true")
    ge_ = sub.add_parser("gapentropy", help="study T1c: entropy deficit of prime gaps, limit D, three-point model, windows to 10^30 (sieve + BPSW)")
    ge_.add_argument("--out", default="gapentropy")
    ge_.add_argument("--quick", action="store_true")
    rz = sub.add_parser("rzeros", help="study Z2: spacing entropy, Lehmer pairs, gap ratio, MI of Riemann zeros at 10^4..10^12 vs GUE and Bogomolny's CUE(N_eff)")
    rz.add_argument("--out", default="rzeros")
    rz.add_argument("--cache", default=None, help="directory for recomputed zero windows (never committed)")
    rz.add_argument("--quick", action="store_true")
    rzp = sub.add_parser("rzeros-paper", help="figures, number macros and table for the Z2 paper")
    rzp.add_argument("--results", default="docs/results/Z2_zero_entropy.json")
    rzp.add_argument("--out", default="docs/paper/zero-entropy")
    bs_ = sub.add_parser("bosesaha", help="study B1: Bose and Saha counting in the integers (condensation into 2, Saha ladder, Fermi sea, NIST)")
    bs_.add_argument("--out", default="bosesaha")
    bs_.add_argument("--cache", default=None, help="directory for the per-x histogram .npz files")
    bs_.add_argument("--upto", type=_num, default=10**10, help="largest x (runs x = 1.25e8 * 2^j up to it, and x itself)")
    bs_.add_argument("--quick", action="store_true")
    gr_ = sub.add_parser("gaprate", help="T1c v1.1: rate of approach of the HL model to D (constants, exact check, paper figure)")
    gr_.add_argument("--out", default="docs/results/T1c_gap_rate.json")
    gr_.add_argument("--paper", default="docs/paper/gap-entropy")
    gr_.add_argument("--quick", action="store_true")
    gp = sub.add_parser("gapentropy-paper", help="figures, number macros and table for the gap-entropy paper")
    gp.add_argument("--results", default="docs/results/T1c_gap_entropy.json")
    gp.add_argument("--out", default="docs/paper/gap-entropy")

    an_ = sub.add_parser("anomaly", help="study A1: pre-registered anomaly search (docs/research/ANOMALY_PREREG.md); ~10 min windows + ~6 min analysis on 4 cores")
    an_.add_argument("--out", default="anomaly")
    an_.add_argument("--quick", action="store_true", help="two small windows only (CI check)")
    mg_ = sub.add_parser("maxgaps", help="study M1: maximal prime gaps vs Cramer / Hardy-Littlewood / extreme values (docs/research/MAXGAP_PREREG.md); ~15 min on 4 cores")
    mg_.add_argument("--work", default="m1work")
    mg_.add_argument("--out", default="docs/results/M1_maxgaps.json")
    mg_.add_argument("--figs", default="docs/paper/maxgaps/figs")
    mg_.add_argument("--quick", action="store_true", help="one small window, small tables (CI check)")
    anp = sub.add_parser("anomaly-paper", help="figures and tables for the A1 paper")
    anp.add_argument("--data", default="anomaly")
    anp.add_argument("--out", default="docs/paper/anomaly")
    mf_ = sub.add_parser("mersenne", help="study U1: Mersenne and Fermat prime heuristics (Wagstaff, sharper per-exponent model, 1/k factor laws, Fermat primes)")
    mf_.add_argument("--out", default="mersenne")
    mf_.add_argument("--quick", action="store_true")
    m2_ = sub.add_parser("mersenne-round2", help="study U1 round 2: re-test of the p = 1 mod 8 lead on Wagstaff and repunit primes")
    m2_.add_argument("--out", default="mersenne2")
    m2_.add_argument("--quick", action="store_true")
    mp_ = sub.add_parser("mersenne-paper", help="figures and number macros for the U1 paper")
    mp_.add_argument("--results", default="docs/results/U1_mersenne_fermat.json")
    mp_.add_argument("--out", default="docs/paper/mersenne-fermat")
    hc = sub.add_parser("harish", help="phase 7H: Harish-Chandra / Selberg: exact prime-geodesic count of the modular surface, explicit formula, bias")
    hc.add_argument("--out", default="harish")
    hc.add_argument("--T", type=int, default=60000)
    hc.add_argument("--quick", action="store_true")

    ar = sub.add_parser("arrow", help="study T1: time, entropy, structure, observation; primon gas; entropy of prime gaps")
    ar.add_argument("--out", default="arrow")
    ar.add_argument("--quick", action="store_true")

    nt = sub.add_parser("nature", help="phase 7A: primes from natural occurrences, reverse-engineered, with fault maps (needs 5,000 zeta zeros)")
    nt.add_argument("--out", default="nature")
    nt.add_argument("--quick", action="store_true")
    pu = sub.add_parser("primeuses", help="phase 7B: where primes do real physical work, vs non-prime alternatives")
    pu.add_argument("--out", default="primeuses")
    pu.add_argument("--quick", action="store_true")
    pr = sub.add_parser("practical", help="phase 7D: N6 benchmarked in real systems (figures p01-p05; needs 5,000 zeta zeros)")
    pr.add_argument("--out", default="practical")
    pr.add_argument("--quick", action="store_true")
    cl = sub.add_parser("clay", help="Clay problems with data: BSD on Cremona's tables, random 3-SAT, lattice Yang-Mills, Fermat Hodge classes")
    cl.add_argument("--out", default="clay")
    cl.add_argument("--part", choices=["all", "bsd", "sat", "ym", "hodge"], default="all")
    cl.add_argument("--data", default=None, help="cache folder for Cremona's allbsd files (downloaded if missing)")
    cl.add_argument("--quick", action="store_true")
    lh = sub.add_parser("lehmer", help="Lehmer's totient problem: rigorous omega bounds, Carmichael numbers to 10^12, near misses, models")
    lh.add_argument("--out", default="lehmer")
    lh.add_argument("--quick", action="store_true")
    lh.add_argument("--x", type=float, default=None, help="Carmichael bound (default 1e12, quick 1e9)")
    op = sub.add_parser("opn", help="odd perfect numbers: near-misses, Descartes-type spoofs, abundancy near 2 (tests OP1-OP7)")
    op.add_argument("--out", default="opn")
    op.add_argument("--quick", action="store_true", help="odd n to 1e7, odd squares to 1e10 (CI)")
    sh = sub.add_parser("shapes", help="phase 7E: physical meaning of unusual shapes (hat/Penrose tilings, E8/Leech, 4D polytopes, knots, exotic spheres)")
    sh.add_argument("--out", default="shapes")
    sh.add_argument("--part", choices=["all", "tiling", "hu", "e8", "poly"], default="all")
    sh.add_argument("--quick", action="store_true")
    rs = sub.add_parser("resist", help="phase 7C: why the primes resist a single useful formula (figures r01-r11)")
    rs.add_argument("--out", default="resist")
    rs.add_argument("--quick", action="store_true")
    zp = sub.add_parser("zetaphys", help="phase 6 K5: every place zeta values / Euler products over primes enter physics, each checked")
    zp.add_argument("--out", default="zetaphys")
    sd = sub.add_parser("selfdensity", help="self numbers: exact carry-series bounds on the density (Kaprekar round 2)")
    sd.add_argument("--out", default="selfdensity.json")
    kp = sub.add_parser("kaprekar", help="phase 7: Kaprekar's patterns (6174 in every base, self numbers, Kaprekar numbers), exhaustive checks")
    kp.add_argument("--out", default="kaprekar")
    kp.add_argument("--quick", action="store_true")
    rj = sub.add_parser("ramanujan", help="phase 7: Ramanujan's open ends and maths without a known use, every checkable item verified")
    rj.add_argument("--out", default="ramanujan")
    rj.add_argument("--quick", action="store_true")
    kl = sub.add_parser("kerala", help="phase 7: the Kerala school, Madhava's corrections to every order, Euler's prime product (figures k01-k05)")
    kl.add_argument("--out", default="kerala")
    kl.add_argument("--quick", action="store_true")
    kl.add_argument("--upto", type=float, default=None, help="Euler product limit (default 1e11, quick 1e8)")
    ro = sub.add_parser("ramanujan-open", help="phase 7 follow-up: push the six open Ramanujan problems (tau, L(Delta), Robin, Brocard, parity)")
    ro.add_argument("--out", default="ramanujan-open")
    ro.add_argument("--quick", action="store_true")
    ro.add_argument("--parts", default=None, help="comma list of tau,L,robin,brocard,parity (default all)")
    rp = sub.add_parser("ramanujan-paper", help="numbers/tables/figures for docs/paper/ramanujan-open from ramanujan-open JSON")
    rp.add_argument("--results", default="docs/results/R7_ramanujan_open.json")
    rp.add_argument("--out", default="docs/paper/ramanujan-open")
    cm = sub.add_parser("constmap", help="phase 6 K6: data + viewer for the interactive constants map")
    cm.add_argument("--results", default="constants/results.json", help="results.json from `nprime constants`")
    cm.add_argument("--out", default="constmap")
    bn = sub.add_parser("bench", help="phase 5: N Prime Bench (NPB-1), tasks G C N K, every baseline on seeds 0-2")
    bn.add_argument("--out", default="bench")
    bn.add_argument("--quick", action="store_true")
    bn.add_argument("--check", default=None, metavar="EXPR", help="check a formula-track submission and exit")
    bn.add_argument("--var", default="x", help="variable of --check (x for task C, n for N and G)")
    bk = sub.add_parser("bench-kaggle", help="phase 5: Kaggle-style package for NPB-1 tasks C and N (hidden solution files)")
    bk.add_argument("--out", default="kaggle")
    bk.add_argument("--rows", type=int, default=200)
    bk.add_argument("--quick", action="store_true")
    bk.add_argument("--seed", type=int, default=0, help="test-draw seed; keep the real competition seed secret")
    cr = sub.add_parser("creative", help="phase 2b: new ways of seeing the primes (angles, nature, constants)")
    cr.add_argument("--out", default="creative")
    cr.add_argument("--quick", action="store_true")
    cr.add_argument("--only", nargs="*", default=None, help="subset of visuals to rebuild")

    em = sub.add_parser("emergence", help="emergence: at what group size does a collective appear, and what starts it")
    em.add_argument("--out", default="emergence")
    em.add_argument("--quick", action="store_true", help="small grids (CI, ~15 s)")
    em.add_argument("--raw", default=None, help="reuse a raw.json from an earlier run (figures + analysis only)")

    nv = sub.add_parser("navier", help="Navier-Stokes blow-up probe: model blow-ups with and without viscosity")
    nv.add_argument("--out", default="navier")
    nv.add_argument("--quick", action="store_true", help="small grids (CI, about a minute)")
    nv.add_argument("--procs", type=int, default=4)
    nv.add_argument("--figs-only", action="store_true", help="redo analysis + figures from out/raw")

    on = sub.add_parser("onset", help="study S1: when a deep sparse network starts to learn (light-cone law)")
    on.add_argument("--out", default="onset")
    on.add_argument("--quick", action="store_true", help="tiny grids, 3 epochs (CI)")
    on.add_argument("--raw", default=None, help="reuse a raw.json from an earlier run (figures only)")
    cz = sub.add_parser("collatz", help="study C: Collatz as an emergent system (no proof attempted)")
    cz.add_argument("--out", default="collatz")
    cz.add_argument("--quick", action="store_true", help="small sizes (seconds), for CI")
    cz.add_argument("--raw", default=None, help="rebuild figures from a saved raw.json")
    h1 = sub.add_parser("he1", help="controlled test of H-E1: onset size vs layout of heterogeneity at fixed spread")
    h1.add_argument("--out", default="he1")
    h1.add_argument("--quick", action="store_true", help="small grids (CI, ~15 s)")
    h1.add_argument("--raw", default=None, help="reuse a raw.json (analysis + figures only)")
    pe = sub.add_parser("emergence-paper", help="numbers, table and figures for the emergence paper")
    pe.add_argument("--he1", default="docs/results/he1/raw.json")
    pe.add_argument("--real", default=None, help="raw.json of emergence-real (needs the firefly intervals)")
    pe.add_argument("--out", default="docs/paper/emergence")
    am = sub.add_parser("altermagnet", help="study AM1: altermagnets as emergent clocks (one-nat test, split bands, chiral-magnon clock)")
    am.add_argument("--out", default="altermagnet")
    am.add_argument("--quick", action="store_true", help="small sizes (about a minute), for CI")
    am.add_argument("--procs", type=int, default=4)
    gt = sub.add_parser("emergence-theory", help="study G1: general theory of emergence (ledger, grades, hierarchy, cascades)")
    gt.add_argument("--out", default="emergence_theory")
    gt.add_argument("--quick", action="store_true", help="small sizes (seconds), for CI")
    gp = sub.add_parser("emergence-theory-paper", help="numbers and figures for the G1 paper")
    gp.add_argument("--results", default="docs/results/G1_emergence_theory.json")
    gp.add_argument("--out", default="docs/paper/emergence-theory")
    gh = sub.add_parser("emergence-hierarchy", help="study G3: hierarchy theorem, oscillator threshold, level budget, mouse brain")
    gh.add_argument("--out", default="emergence_hierarchy")
    gh.add_argument("--quick", action="store_true", help="small sizes (seconds), no data download, for CI")
    gh.add_argument("--cache", default=None, help="folder for the DANDI:000017 NWB files (about 0.8 GB); omit to skip the brain test")
    ghp = sub.add_parser("emergence-hierarchy-paper", help="numbers, tables and figures for the G3 sections of the G1 paper")
    ghp.add_argument("--results", default="docs/results/G3_emergence_hierarchy.json")
    ghp.add_argument("--out", default="docs/paper/emergence-theory")
    lc = sub.add_parser("living-clocks", help="study LC1: quantity of time in living clocks (SCN neurons, flies, people; pre-registered)")
    lc.add_argument("--out", default="living-clocks")
    lc.add_argument("--cache", default=None)
    lc.add_argument("--quick", action="store_true")
    lcf = sub.add_parser("living-clocks-figs", help="figures of study LC1 from its results.json")
    lcf.add_argument("--results", default="docs/results/LC1_living_clocks.json")
    lcf.add_argument("--out", default="docs/research/living-clocks")
    bo = sub.add_parser("brain-onset", help="study G4: pre-registered test of abrupt brain-wide order under anaesthesia (DANDI:000458)")
    bo.add_argument("--cache", required=True, help="folder for the cached units/epochs (.npz, about 1.5 GB; fetched over HTTP range reads)")
    bo.add_argument("--out", default="brain_onset")
    bo.add_argument("--workers", type=int, default=4)
    bop = sub.add_parser("brain-onset-figs", help="figures and numbers for study G4")
    bop.add_argument("--results", default="docs/results/G4_brain_onset.json")
    bop.add_argument("--out", default="docs/results/brain_onset")
    stp = sub.add_parser("sleep-time", help="study G5: emergence in natural sleep and the brain's time count N_T")
    stp.add_argument("--cache", required=True, help="folder for sleep units/states (.npz; DANDI:000061, 001695)")
    stp.add_argument("--g4cache", required=True, help="folder of study G4 (.npz; DANDI:000458)")
    stp.add_argument("--out", default="sleep_time")
    stp.add_argument("--workers", type=int, default=4)
    arc = sub.add_parser("archives", help="study K2: the records law in ice cores (GICC05, WD2014, volcanic ties) and figures")
    arc.add_argument("--cache", default="k2_cache")
    arc.add_argument("--out", default="k2_archives")
    arc.add_argument("--quick", action="store_true", help="skip the theory table")
    aio = sub.add_parser("ai-onset", help="study AI1: do AI abilities switch on at one nat? (train needs torch)")
    aio.add_argument("what", choices=["train", "bigbench", "pythia"])
    aio.add_argument("--family", nargs="+", default=["add", "grok", "ind", "sel"])
    aio.add_argument("--data", help="bigbench: folder of BIG-G full logs; pythia: evals/pythia-v1 folder")
    aio.add_argument("--out", default="ai_onset")
    aio.add_argument("--procs", type=int, default=4)
    sep = sub.add_parser("sleep-emergence", help="study SE1: sleep order across thalamus/neocortex; cells to tissue in cultures")
    sep.add_argument("--cache", required=True, help="folder for .npz extracts (DANDI:000056, 000041, 002020)")
    sep.add_argument("--g5cache", help="folder of study G5 (.npz; DANDI:000061, 001695) for the S7 re-analysis")
    sep.add_argument("--out", default="docs/results/SE1_sleep_emergence.json")
    sep.add_argument("--parts", default="sleep,culture,g5")
    sep.add_argument("--workers", type=int, default=4)
    sef = sub.add_parser("sleep-emergence-figs", help="figures for study SE1")
    sef.add_argument("--results", default="docs/results/SE1_sleep_emergence.json")
    sef.add_argument("--out", default="docs/results/sleep_emergence")
    stf = sub.add_parser("sleep-time-figs", help="figures and summary for study G5")
    stf.add_argument("--results", default="docs/results/G5_sleep_time.json")
    stf.add_argument("--out", default="docs/results/sleep_time")
    gf = sub.add_parser("geo-fetch", help="study GE1: download rainfall and night-light data to a cache folder")
    gf.add_argument("--cache", required=True)
    gf.add_argument("--only", choices=["rain", "lights", "all"], default="all")
    mo = sub.add_parser("monsoon", help="study GE1 part M: monsoon emergence, onset, entropy production, time count")
    mo.add_argument("--cache", required=True)
    mo.add_argument("--out", default="monsoon")
    cl = sub.add_parser("citylights", help="study GE1 part U: settlement coherence and percolation in night lights")
    cl.add_argument("--cache", required=True)
    cl.add_argument("--out", default="citylights")
    gfg = sub.add_parser("geo-figs", help="figures, GIS maps and GeoJSON for study GE1")
    gfg.add_argument("--cache", required=True)
    gfg.add_argument("--monsoon", default="docs/results/GE1_monsoon.json")
    gfg.add_argument("--city", default="docs/results/GE1_citylights.json")
    gfg.add_argument("--citydir", default="citylights", help="folder with composite_<year>.npy from `citylights`")
    gfg.add_argument("--out", default="docs/results/monsoon_city")
    eg = sub.add_parser("emergent-gravity", help="study G2: gravity, spacetime and constants under the one-nat test")
    eg.add_argument("--out", default="emergent_gravity")
    eg.add_argument("--quick", action="store_true", help="small sizes (about a minute), for CI")
    eg.add_argument("--cache", default=None, help="cache for SYK spectra (never commit it)")
    egp = sub.add_parser("emergent-gravity-paper", help="numbers and figures for the G2 section of the G1 paper")
    egp.add_argument("--results", default="docs/results/G2_emergent_gravity.json")
    egp.add_argument("--out", default="docs/paper/emergence-theory")
    go = sub.add_parser("gravity-onset", help="study G2b: quenched and hyperbolic random tensor networks, true geometry threshold")
    go.add_argument("--out", default="gravity_onset")
    go.add_argument("--quick", action="store_true", help="small sizes (about a minute), for CI")
    go.add_argument("--procs", type=int, default=None, help="worker processes (default: up to 4)")
    go.add_argument("--only", nargs="*", default=None, help="recompute only these steps (validation, hyperbolic_annealed, flat_quenched, flat_purification, hyperbolic_quenched); keep the rest from OUT/results.json")
    gop = sub.add_parser("gravity-onset-figures", help="figures for study G2b")
    gop.add_argument("--results", default="docs/results/G2b_gravity_onset.json")
    gop.add_argument("--out", default="docs/figures/gravity-onset")
    er = sub.add_parser("emergence-real", help="test the emergence onset rule on public data (fireflies, neurons)")
    er.add_argument("--cache", default="emergence_data", help="download cache (never commit it)")
    er.add_argument("--out", default="emergence_real")
    er.add_argument("--sessions", type=int, default=None, help="use only the first k neuron sessions")
    er.add_argument("--raw", default=None, help="reuse a raw.json from an earlier run (figures only)")

    sp = sub.add_parser("satphase", help="study C1 (Clay / P vs NP): the SAT phase transition, solution-space geometry, solver cost near the threshold, and factoring as SAT")
    sp.add_argument("--out", default="satphase")
    sp.add_argument("--quick", action="store_true", help="small grids (CI, ~30 s)")
    sp.add_argument("--raw", default=None, help="reuse a raw.json from an earlier run (figures + analysis only)")
    sp.add_argument("--no-figs", action="store_true", help="compute only, skip figures")
    tb = sub.add_parser("turbulence", help="study K1: Kolmogorov intermittency on DNS data (NREL OEDI + own DNS), Sabra shell model, models, entropy/network/geometry views")
    tb.add_argument("--work", default="turb_work", help="data cache (never commit it)")
    tb.add_argument("--out", default="turbulence")
    tb.add_argument("--quick", action="store_true", help="32^3 DNS + short Sabra run (CI, ~30 s)")
    tb.add_argument("--figures-only", action="store_true", help="rebuild figures from --out/results.json")
    ab = sub.add_parser("abc", help="study ABC1: the abc conjecture three ways (exhaustive hits, local models vs OEIS A216370, Hall/Pillai)")
    ab.add_argument("--out", default="abc")
    ab.add_argument("--quick", action="store_true", help="c <= 1e6, models to 1e7 (CI, ~1 min)")
    ab.add_argument("--hits", default=None, help="reuse an hits .npz from an earlier search")
    ab.add_argument("--figures-only", action="store_true", help="rebuild figures from --out/results.json")
    pl = sub.add_parser("pillai", help="study P8: Pillai's conjecture with data (census, counting law, gap growth, occupancy)")
    pl.add_argument("--out", default="pillai")
    pl.add_argument("--quick", action="store_true", help="small bounds (CI, ~20 s)")
    pl.add_argument("--workers", type=int, default=4)
    mn = sub.add_parser("meaning", help="phase 7M: meanings for maths with no known use (emergence, networks, entropy), figures m01-m09")
    mn.add_argument("--out", default="meaning")
    mn.add_argument("--quick", action="store_true", help="small sizes (CI, ~20 s)")
    mn.add_argument("--raw", default=None, help="reuse an M_meaning.json (figures only)")
    tu = sub.add_parser("turing", help="Turing robustness: when do reaction-diffusion patterns appear robustly")
    tu.add_argument("--out", default="turing")
    tu.add_argument("--quick", action="store_true", help="small samples (CI, ~10 s)")
    tu.add_argument("--raw", default=None, help="reuse a raw.json from an earlier run (figures + analysis only)")
    zn = sub.add_parser("zetanuclear", help="study Z1: Riemann zeros vs real nuclear spectra (GOE/GUE/Poisson, calibrated)")
    zn.add_argument("--cache", default="data/nuclear", help="download cache (never commit it)")
    zn.add_argument("--out", default="zeta_nuclear")
    zn.add_argument("--quick", action="store_true", help="few Monte Carlo repetitions (CI, ~4 min)")
    zn.add_argument("--raw", default=None, help="reuse a results.json from an earlier run (figures only)")
    ck = sub.add_parser("chakravala", help="phase 7E: why Bhaskara's chakravala is efficient (exact scan vs continued fractions)")
    ck.add_argument("--out", default="chakravala")
    ck.add_argument("--upto", type=float, default=1e7)
    ck.add_argument("--quick", action="store_true", help="d up to 10^5 (CI)")
    hg = sub.add_parser("hodge", help="study H1: Hodge conjecture computations (Fermat, K3, CM abelian)")
    hg.add_argument("--out", default="hodge")
    hg.add_argument("--quick", action="store_true")
    hg.add_argument("--figs", default=None, help="also write figures to this folder")

    args = ap.parse_args(argv)

    if args.cmd == "cern-more":
        from .cern_more import run as _cmrun, summary as _cmsum
        _r = _cmrun(args.cache, args.out)
        print(_cmsum(_r))
        if args.figs:
            from .cern_more_figs import figures as _cmfig
            _cmfig(_r, args.figs)
        return
    if args.cmd == "yangmills":
        from .yangmills_runs import run_all
        run_all(args.cache, args.out, quick=args.quick, analyse_only=args.analyse_only)
        return
    if args.cmd == "quantity":
        from .quantity import run as _qrun
        _qrun(args.out, quick=args.quick)
        return
    if args.cmd == "physclocks":
        from .physclocks import run as _pcrun
        res = _pcrun(args.out, quick=args.quick)
        if args.figs:
            from .physclocks_figs import make as _pcfigs
            import os as _os
            _pcfigs(res, args.figs, lab_json=_os.path.join(_os.path.dirname(__file__), "..", "docs", "results", "Q1_real_clocks.json"))
        return
    if args.cmd == "clocks":
        from .clockdata import run as _crun
        _crun(args.out, quick=args.quick, skip_kinesin=args.skip_kinesin)
        return
    if args.cmd == "time-second-law":
        from .second_law import run as _slrun
        _slrun(args.out, quick=args.quick, paper=args.paper)
        return
    if args.cmd == "cern":
        from .cern_collisions import run as _cerun
        r = _cerun(args.out, sumdir=args.sum, lhcb_dir=args.lhcb)
        if args.figs:
            from .cern_collisions_figs import figures as _cefig
            _cefig(r, args.figs)
        return
    if args.cmd == "pulsars":
        from .pulsar_clock import run as _pcrun, figures as _pcfig
        import json as _json
        import os as _os
        r = _pcrun(args.out, limit=args.limit)
        with open(_os.path.join(args.out, "PSR1_series.json")) as f:
            _pcfig(r, args.out, _json.load(f))
        return
    if args.cmd == "qclock":
        from .quantum_clock import run as _qcrun
        _qcrun(args.out, quick=args.quick)
        return
    if args.cmd == "qsquare":
        from .qsquare import run as _qsrun
        _qsrun(args.out, quick=args.quick, paper=args.paper)
        return
    if args.cmd == "zeroclock":
        from .zeroclock import run as _zcrun, figures as _zcfig
        R = _zcrun(args.out, quick=args.quick, theory_only=args.theory_only, cache=args.cache)
        if not args.theory_only:
            import json as _json
            R = _zcfig(R, args.out, cache=args.cache)
            _json.dump(R, open(args.out.rstrip("/") + "/results.json", "w"), indent=1)
        return
    if args.cmd == "primes-dead":
        from .primes_dead import run as _pdrun
        _pdrun(args.out, quick=args.quick)
        return
    if args.cmd == "optclock":
        from .optclock import run as _ocrun
        _ocrun(args.out, quick=args.quick)
        return
    if args.cmd == "optclock-paper":
        from .paper_optclock import make as _ocmake
        print(_ocmake(args.results, args.out))
        return
    if args.cmd == "primeclock":
        from .primeclock import run as _pcrun
        r = _pcrun(args.out, quick=args.quick, N=args.N, whole_json=args.whole_json)
        print(f"done in {r['seconds']:.0f} s -> {args.out}/results.json")
        return
    if args.cmd == "primeclock-check":
        from .primeclock_check import run as _pckrun
        r = _pckrun(args.out, upto=args.upto, whole_json=args.whole)
        import json as _json
        print(_json.dumps(r["checks"], indent=1))
        return
    if args.cmd == "primeclock-paper":
        from .paper_primeclock import make as _pcmake
        print(_pcmake(args.results, args.out))
        return
    if args.cmd == "quantity-paper":
        from .paper_quantity import make as _qmake
        print(_qmake(args.results, args.out))
        return
    if args.cmd == "instant-price":
        from .instant_price import run as _iprun, write_tex as _ipw
        r = _iprun(args.out, quick=args.quick)
        if args.paper:
            print(_ipw(r, args.paper))
        return
    if args.cmd == "maxent-primes":
        from .maxent_primes import run as _merun
        _merun(args.out, quick=args.quick)
        return
    if args.cmd == "uncertainty":
        from .quantum_uncertainty import run as _urun
        _urun(args.out, quick=args.quick)
        return
    if args.cmd == "uncertainty-paper":
        from .paper_uncertainty import make as _umake
        print(_umake(args.results, args.out))
    if args.cmd == "onset-theorem":
        from .onset_theorem import run as _otrun
        _otrun(args.out, quick=args.quick)
        return
    if args.cmd == "onset-theorem-paper":
        from .onset_theorem_figs import make as _otmake
        print(_otmake(args.results, args.out))
    if args.cmd == "arrow-stages":
        from .arrow_stages import run as _asrun
        _asrun(args.out, quick=args.quick, cache=args.cache)
        return
    if args.cmd == "arrow-stages-paper":
        from .paper_arrow_stages import make as _asmake
        print(_asmake(args.results, args.out))
        return
    if args.cmd == "life-onset":
        from . import life_onset as _ol
        if args.amend:
            _ol.run_amendment(args.amend, args.out)
        elif args.split:
            _ol.run_split(f"{args.out}/OL_life_onset.json")
        else:
            _ol.run(args.out, quick=args.quick)
        return
    if args.cmd == "life-onset-paper":
        from .paper_life_onset import run as _olp
        print(_olp(args.results, args.out))
        return
    if args.cmd == "origin":
        from .origin import run as _orun
        _orun(args.out, quick=args.quick)
        return
    if args.cmd == "origin-paper":
        from .paper_origin import make as _omake
        print(_omake(args.results, args.series, args.out))
        return
    if args.cmd == "blackhole":
        from .blackhole import run as _bhrun
        _bhrun(args.out, quick=args.quick)
        return
    if args.cmd == "blackhole-paper":
        from .paper_blackhole import run as _bhp
        _bhp(args.results, args.out)
        return
    if args.cmd == "relativity":
        from .relativity import run as _rlrun
        _rlrun(args.out, quick=args.quick)
        return
    if args.cmd == "relativity-paper":
        from .paper_relativity import run as _rlp
        _rlp(args.results, args.out)
        return
    if args.cmd == "count":
        from .sieve import prime_pi
        t = time.perf_counter()
        print(f"pi({args.x:,}) = {prime_pi(args.x):,}   [{time.perf_counter() - t:.2f} s]")
    elif args.cmd == "verify":
        from .sieve import pi_checkpoints
        from .known import PI_POW10
        ks = [k for k in PI_POW10 if 10**k <= args.upto]
        t = time.perf_counter()
        got = pi_checkpoints([10**k for k in ks])
        ok = True
        for k in ks:
            good = got[10**k] == PI_POW10[k]
            ok &= good
            print(f"pi(10^{k:<2}) = {got[10**k]:>16,}   published {PI_POW10[k]:>16,}   {'OK' if good else 'FAIL'}")
        print(f"{'ALL OK' if ok else 'MISMATCH'}   [{time.perf_counter() - t:.1f} s]")
        sys.exit(0 if ok else 1)
    elif args.cmd == "store":
        from .store import write_store, verify_store
        if args.action == "build":
            write_store(args.path, args.upto)
        sys.exit(0 if verify_store(args.path) else 1)
    elif args.cmd in ("render", "wallpaper"):
        from .scenes import SCENES
        from .export import save_png, WALLPAPERS
        if args.cmd == "wallpaper":
            W, H = (WALLPAPERS[args.preset] if args.preset in WALLPAPERS
                    else map(int, args.preset.lower().split("x")))
        else:
            W, H = (map(int, args.size.lower().split("x")) if "x" in args.size.lower()
                    else (int(args.size), int(args.size)))
        kw = dict(width=W, height=H, theme=args.theme)
        if args.n:
            kw["n"] = args.n
        if args.overlay:
            if args.scene not in ("ulam", "sacks"):
                sys.exit("--overlay works with the ulam and sacks scenes")
            kw["overlay"] = args.overlay
        img = SCENES[args.scene](**kw)
        if args.out.lower().endswith(".svg"):
            from .render import Canvas
            from .export import save_svg
            if args.overlay:
                sys.exit("--overlay is drawn on the raster image; use .png for overlays")
            r = save_svg(Canvas.last, args.out, academic=args.academic, corner=args.corner,
                         meta={"Description": f"nprime {args.cmd} {args.scene}"})
            print(f"{args.out}  ({r['vector_points']:,} vector points, {r['raster_layers']} embedded raster layer(s))")
            sys.exit(0)
        save_png(img, args.out, academic=args.academic, corner=args.corner,
                 meta={"Description": f"nprime {args.cmd} {args.scene}"})
        print(args.out)
    elif args.cmd == "animate":
        from .scenes import ANIMATIONS
        from .export import save_gif, save_video
        W, H = (map(int, args.size.lower().split("x")) if "x" in args.size.lower()
                else (int(args.size), int(args.size)))
        kw = dict(width=W, height=H, theme=args.theme)
        if args.scene == "explicit":
            kw["hold"] = 12 if args.out.endswith(".gif") else args.fps   # one second per step
        else:
            kw["frames"] = args.frames
            if args.n:
                kw["end" if args.scene == "polar-zoom" else "n"] = args.n
        frames = ANIMATIONS[args.scene](**kw)
        if args.out.endswith(".gif"):
            save_gif(list(frames), args.out, fps=min(args.fps, 25), academic=args.academic, corner=args.corner)
        else:
            save_video(frames, args.out, fps=args.fps, academic=args.academic, corner=args.corner)
        print(args.out)
    elif args.cmd == "studio":
        from .studio import serve
        serve(args.port)
    elif args.cmd == "list":
        from .scenes import SCENES, ANIMATIONS
        from .export import WALLPAPERS
        from .render import THEMES
        from .formulas.generators import GENERATORS
        print("Stills (nprime render / wallpaper):")
        for k in STILLS:
            print(f"  {k:11} {_first(SCENES[k].__doc__)}")
        print("Animations (nprime animate, .gif / .mp4 / .webm):")
        for k in MOVIES:
            print(f"  {k:11} {_first(ANIMATIONS[k].__doc__)}")
        print("Wallpaper presets: " + ", ".join(f"{k} {w}x{h}" for k, (w, h) in WALLPAPERS.items()))
        print("Themes: " + ", ".join(THEMES))
        print("Overlays (ulam, sacks): " + ", ".join(k for k in GENERATORS if k in ("euler", "legendre", "fung_ruby", "euler79")))
    elif args.cmd == "pack":
        from .pack import build_pack
        build_pack(args.out, quick=args.quick, theme=args.theme)
    elif args.cmd == "score":
        from . import harness as Hn
        rows = [Hn.score_sieve(10**9)] + [Hn.score_polynomial(k) for k in ("euler", "legendre", "fung_ruby", "euler79")] \
            + [Hn.score_jsww(20_000), Hn.score_mills(6), Hn.score_willans(12), Hn.score_rowland(), Hn.score_mersenne(200), Hn.score_fermat()]
        print(f"{'formula':34} {'purity':>9} {'coverage':>10} {'1st fail':>9}  fails by")
        for r_ in rows:
            ff = r_.get("first_failure")
            print(f"{r_['name'][:34]:34} {r_['purity']:9.4f} {r_.get('coverage', float('nan')):10.3g} "
                  f"{'-' if ff is None else ff:>9}  {r_['fails_by']}")
    elif args.cmd == "constants":
        from .constants import run as run_constants
        s = run_constants(args.out, quick=args.quick)
        print(f"{s['tests']} formula-search tests, {len(s['significant'])} significant after Holm, "
              f"{sum(r['kind'] == 'phys' for r in s['significant'])} of them physical; figures and results in {args.out}/  [{s['seconds']} s]")
    elif args.cmd == "candidates":
        from .candidates import run as run_candidates
        r = run_candidates(args.out, quick=args.quick)
        print(f"N1 best A = {r['N1']['best_A']} (+{r['N1']['gain_vs_euler']:.1%} primes vs Euler); "
              f"N4 decodes {r['N4']['decoded_ok']}; figures and candidates.json in {args.out}/  [{r['seconds']} s]")
    elif args.cmd == "rtime-paper":
        from .record_time import paper_figs
        paper_figs(args.out)
        print(f"paper figures in {args.out}/")
    elif args.cmd == "rtime":
        from .record_time import run as run_rtime
        R = run_rtime(args.out)
        print(f"figures rt01-rt02 and results.json in {args.out}/  [{R['seconds']} s]")
    elif args.cmd == "etime-paper":
        from .paper_etime import run as run_paper
        run_paper(args.out)
        print(f"paper figures in {args.out}/")
    elif args.cmd == "bigbang":
        from . import bigbang as BBM
        from . import bigbang_figs as BBF
        if not args.figs_only:
            BBM.run(args.out, quick=args.quick, nstep=args.steps)
        ch = Path(args.out) / "chains.npz"
        for p in BBF.make(Path(args.out) / "BB1_bigbang.json", ch if ch.exists() else None, args.out):
            print(p)
    elif args.cmd == "cosmo":
        from . import cosmo as CO
        from . import cosmo_figs as CF
        if args.figs_only:
            R = CO.redo_ledger(args.out)
        else:
            R = CO.run(args.out, quick=args.quick, nstep=args.steps)
        for p in CF.make_all(args.out):
            print(p)
        print(f"cosmo.json in {args.out}/")
    elif args.cmd == "cosmo-opt":
        from . import cosmo_opt as CO2
        R = CO2.run(args.out, chains_path=args.chains, quick=args.quick or args.chains is None)
        if not args.no_figs:
            from . import cosmo_opt_figs as CF2
            for p in CF2.make_all(args.out):
                print(p)
        print(f"results.json in {args.out}/  [{R['seconds']} s]")
    elif args.cmd == "cosmo-opt-paper":
        from . import cosmo_opt_figs as CF2
        print(CF2.paper_figs(args.results, args.out))
    elif args.cmd == "cosmo-paper":
        from . import cosmo_figs as CF
        print(CF.paper_figs(args.results, args.chains, args.out))
    elif args.cmd == "singularity":
        from .singularity import run as run_sg
        R = run_sg(args.out, quick=args.quick, paper_dir=args.paper)
        print(f"figures sg01-sg06 and results.json in {args.out}/  [{R['seconds']} s]")
    elif args.cmd == "etime":
        from .entropic_time import run as run_etime
        R = run_etime(args.out)
        print(f"figures et01-et12 and results.json in {args.out}/  [{R['seconds']} s]")
    elif args.cmd == "chakravala":
        from .chakravala import run as run_ck
        R = run_ck(out=args.out, upto=int(args.upto), quick=args.quick)
        print(f"{R['n_d']} d; L1 holds for {R['L1_holds']}; pooled C/R = {R['pooled'][-1]['C_over_R']:.7f}; chakravala.json in {args.out}/")
    elif args.cmd == "legendre":
        from .legendre import run as run_lg
        R = run_lg(args.out, quick=args.quick, procs=args.procs)
        assert R["D1"]["fail_L"] == 0 and R["D1"]["fail_O_left"] == 0 and R["D1"]["fail_O_right"] == 0
        assert R["D1"]["left_square"] == 0 and not any(R["D1"]["excl_violations"].values())
        print(f"L1: Legendre/Oppermann hold for n <= {R['N1']}; legendre.json in {args.out}/")
    elif args.cmd == "legendre-paper":
        from .legendre_paper import build
        build(args.data, args.out)
    elif args.cmd == "erdos":
        import json as _j, os as _os
        from .erdos import grimm, lcmgap, lcmblocks, woods
        _os.makedirs(args.out, exist_ok=True)
        q = args.quick
        R = dict(grimm=grimm.verify(1, 10**8 if q else 10**10),
                 lcmgap=lcmgap.run(10**8 if q else 10**12, 10**15 if q else 10**21),
                 lcmblocks=lcmblocks.search(10**12 if q else 10**21),
                 woods_pairs=woods.search(1, 10**7 if q else 10**9, 2),
                 woods_triples=woods.search(1, 10**7 if q else 10**9, 3))
        assert R["grimm"]["failures"] == 0 and not R["lcmgap"]["failures"] and not R["woods_triples"]["hits"]
        with open(_os.path.join(args.out, "erdos.json"), "w") as f:
            _j.dump(R, f, indent=1, default=str)
        print(f"Grimm ok to {R['grimm']['hi']:.3g}; #458 ok; #677 {len(R['lcmblocks']['hits'])} coincidences; erdos.json in {args.out}/")
    elif args.cmd == "mersenne":
        from .mersenne import run as run_mf
        R = run_mf(args.out, quick=args.quick)
        print(f"U1 done: M6 ratio {R['M6']['ratio']:.4f}, F1 {R['F1']['observed']} vs {R['F1']['expected']:.2f}; mersenne_fermat.json in {args.out}/")
    elif args.cmd == "mersenne-round2":
        from .mersenne_round2 import run as run_m2
        R = run_m2(args.out, quick=args.quick)
        print(f"R1 p={R['R1']['p_1mod8']:.3f}  R2 p={R['R2']['p_1mod8']:.3f}  R3 p={R['R3']['p_v2']:.3f}; round2.json in {args.out}/")
    elif args.cmd == "mersenne-paper":
        from .paper_mersenne import run as run_mp
        run_mp(args.results, args.out)
        print(f"figures and numbers.tex in {args.out}/")
    elif args.cmd == "gapentropy":
        from .gapentropy import run as run_ge
        R = run_ge(args.out, quick=args.quick)
        print(f"D = {R['D']['bits']} bits; {len(R['windows'])} windows; gapentropy.json in {args.out}/")
    elif args.cmd == "rzeros":
        from .rzeros.study import run as run_rz
        R = run_rz(args.out, quick=args.quick, cache=args.cache)
        print(f"kappa = {R['constants']['kappa']:.5f}; {len(R['windows'])} windows; rzeros.json in {args.out}/")
    elif args.cmd == "rzeros-paper":
        from .rzeros.paper import run as run_rzp
        run_rzp(args.results, args.out)
        print(f"figures, numbers.tex and table.tex in {args.out}/")
    elif args.cmd == "bosesaha":
        from .bosesaha import run as run_bs
        xs = [125 * 10**6 * 2**j for j in range(40) if 125 * 10**6 * 2**j <= args.upto]
        if args.upto not in xs:
            xs.append(args.upto)
        R = run_bs(args.out, xs=xs, quick=args.quick, cache=args.cache)
        X = max(R["runs"], key=int); r = R["runs"][X]
        print(f"x = {X}: transition at k = 2 log log x = {r['two_L']:.2f}; c = {r['c_fit']:.3f}; figures in {args.out}/")
    elif args.cmd == "harish":
        from .harish import run as run_hc
        R = run_hc(args.out, T=args.T, quick=args.quick)
        print(f"T={R['T']} x_max={R['x_max']:.3g} audit_ok={R['audit_ok']} B={R['B_fit']:.3f}; harish.json in {args.out}/")
    elif args.cmd == "gaprate":
        from .gaprate import run as run_gr, paper as paper_gr
        R = run_gr(args.out, quick=args.quick)
        if args.paper:
            paper_gr(args.out, args.paper)
        k = R["constants"]
        print(f"c1 = {k['c1']:.6f}, c0 = {k['c0']:.6f}, R1 = {k['R1']:.10f}; {len(R['rows'])} exact rows in {args.out}")
    elif args.cmd == "gapentropy-paper":
        from .paper_gapentropy import run as run_gp
        run_gp(args.results, args.out)
        print(f"figures, numbers.tex and table.tex in {args.out}/")
    elif args.cmd == "anomaly":
        from . import anomaly as A, anomaly_explore as AX
        import json as _json
        if args.quick:
            obs = A.window_counts(10**10, 4 * 10**7, blk=10**7)
            rows = A.test_table(obs, A.predictions(obs))
            t1 = [r for r in rows if r["test"].startswith("T1")]
            print(f"quick: {len(rows)} tests computed (4 blocks only: a smoke test, not a statistical test)")
            g = AX.moments((0, 30))
            print(f"quick: interior sums for g=30: {g[0]:.4f}, {g[1]:.4f}")
        else:
            A.run(args.out)
            print(_json.dumps(A.analyse(args.out, "docs/results/A1_anomaly_search.json"), indent=1))
            print(_json.dumps(A.analyse(args.out, "docs/results/A1x_higher_order.json", predict=AX.predictions_x1), indent=1))
    elif args.cmd == "maxgaps":
        import json as _json
        if args.quick:
            from .maxgaps import run as run_mg
            print(_json.dumps(run_mg(args.work, quick=True), indent=1, default=str)[:4000])
        else:
            from .maxgaps_full import main as mg_main
            r = mg_main(["--work", args.work, "--out", args.out, "--figs", args.figs])
            print(_json.dumps({k: r[k] for k in ("total_primes", "gev_pooled", "k3_fit")}, indent=1))
    elif args.cmd == "anomaly-paper":
        from .anomaly_figs import make
        make(args.data, args.out)
        print(f"figures in {args.out}/figs, tables in docs/results/A1_tables.json")
    elif args.cmd == "arrow":
        from .arrow import run as run_arrow
        R = run_arrow(args.out, quick=args.quick)
        print(f"12 experiments, figures te01-te11 + GIF, results.json in {args.out}/  [{R['seconds']} s]")
    elif args.cmd == "nature":
        from .nature import run as run_nature
        r = run_nature(args.out, quick=args.quick)
        print(f"N6 first error at n = {r['N6']['rows']['97']['first_error']}, spectral-only at {r['N6']['rows']['0']['first_error']}; "
              f"figures and nature.json in {args.out}/  [{r['seconds']} s]")
    elif args.cmd == "primeuses":
        from .prime_uses import run as run_uses
        r = run_uses(args.out, quick=args.quick)
        print(f"figures n09-n15 and uses.json in {args.out}/  [{r['seconds']} s]")
    elif args.cmd == "shapes":
        import time as _t
        t0 = _t.time()
        if args.part in ("all", "tiling"):
            from .shapes_tiling import run as run_t
            run_t(args.out, quick=args.quick)
        if args.part in ("all", "hu"):
            from .shapes_hu import run as run_h
            run_h(args.out, quick=args.quick)
        if args.part in ("all", "e8"):
            from .shapes_e8 import run as run_e
            run_e(args.out, quick=args.quick)
        if args.part in ("all", "poly"):
            from .shapes_poly import run as run_p
            run_p(args.out, quick=args.quick)
        print(f"figures t01-t10, e01-e08, k01-k08 and shapes_*.json in {args.out}/  [{_t.time()-t0:.0f} s]")
    elif args.cmd == "practical":
        from .practical import run as run_practical
        r = run_practical(args.out, quick=args.quick)
        print(f"figures p01-p05 and practical.json in {args.out}/  [{r['seconds']} s]")
    elif args.cmd == "clay":
        import os as _os
        parts = ["bsd", "sat", "ym", "hodge"] if args.part == "all" else [args.part]
        for part in parts:
            sub_out = _os.path.join(args.out, part)
            if part == "bsd":
                from .clay_bsd import run as run_part
                r = run_part(sub_out, quick=args.quick, data=args.data)
            else:
                mod = __import__(f"nprime.clay_{part}", fromlist=["run"])
                r = mod.run(sub_out, quick=args.quick)
            print(f"clay {part}: {sub_out}/  [{r['seconds']} s]")
    elif args.cmd == "lehmer":
        from .lehmer.study import run as run_lehmer
        R = run_lehmer(args.out, quick=args.quick, X=int(args.x) if args.x else None)
        b = R["bounds"]
        print(f"index>=3 => omega >= {b['k3_no3_exact_small53']['omega_lower_bound']} (exact check); "
              f"3|n => omega >= {b['three_divides']['omega_lower_bound']:,}; "
              f"{R['near_miss']['count']} Carmichael numbers, Pinch counts match: {R['near_miss']['pinch_counts_match']}; "
              f"lehmer.json in {args.out}/  [{R['seconds']} s]")
    elif args.cmd == "opn":
        from .opn_figs import run as run_opn
        run_opn(args.out, quick=args.quick)
        print(f"results.json and figures o01-o08 in {args.out}/")
    elif args.cmd == "resist":
        from .resist import run as run_resist
        r = run_resist(args.out, quick=args.quick)
        print(f"11 figures and resist.json in {args.out}/  [{r['seconds']} s]")
    elif args.cmd == "zetaphys":
        from .zeta_physics import run as run_zp
        s = run_zp(args.out)
        print(f"{len(s['entries'])} entries, {s['checks_passed']}/{s['checks']} checks pass, primes to 1e8; "
              f"catalogue.json, results.md and figures in {args.out}/  [{s['seconds']} s]")
    elif args.cmd == "selfdensity":
        import json as _json
        from .selfdensity import run as run_sd
        rows = run_sd()
        with open(args.out, "w") as fh:
            _json.dump(rows, fh, indent=1)
        for r in rows:
            print(f"base {r['base']}: {r['lower']} <= delta <= {r['upper']}  (formula {r['formula']}, refuted: {r['formula_refuted']})")
    elif args.cmd == "kaprekar":
        from .kaprekar import run as run_kp
        d = run_kp(args.out, quick=args.quick)
        print(f"Kaprekar: {d['n_passed']}/{d['n_checks']} checks pass in {d['seconds']} s -> {args.out}")
    elif args.cmd == "ramanujan":
        from .ramanujan import run as run_rj
        d = run_rj(args.out, quick=args.quick)
        print(f"{len(d['ramanujan'])} Ramanujan items, {len(d['structures'])} structures; "
              f"{d['n_passed']}/{d['n_checks']} checks pass; catalogue.json, results.md, figures in {args.out}/  [{d['seconds']} s]")
    elif args.cmd == "kerala":
        from .kerala import run as run_kl
        d = run_kl(args.out, quick=args.quick, upto=int(args.upto) if args.upto else None)
        print(f"{len(d['catalogue'])} Kerala items; {d['n_passed']}/{d['n_checks']} checks pass; "
              f"kerala.json, results.md, figures in {args.out}/  [{d['seconds']} s]")
    elif args.cmd == "ramanujan-open":
        from .ramanujan_open import run as run_ro
        d = run_ro(args.out, quick=args.quick, parts=args.parts.split(',') if args.parts else None)
        import json as _j
        print(_j.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("seconds", "N", "T")}) for k, v in d.items()}))
    elif args.cmd == "ramanujan-paper":
        from .paper_ramanujan import run as run_rp
        print(run_rp(args.results, args.out))
    elif args.cmd == "constmap":
        from .constmap import run as run_constmap
        d = run_constmap(args.results, args.out)
        print(f"{len(d['nodes'])} constants, {len(d['edges'])} links -> {args.out}/map-data.json, map.js, map.css")
    elif args.cmd == "bench":
        from . import bench as BN
        if args.check:
            try:
                _, _, rep = BN.check_formula(args.check, args.var)
                print("OK formula track:", rep)
            except BN.FormulaError as e:
                print("REJECTED:", e)
                sys.exit(1)
        else:
            r = BN.run(args.out, quick=args.quick)
            for t in "CNGK":
                best = sorted(r["tasks"][t]["results"].items(), key=lambda kv: kv[1]["score"] * (-1 if t == "G" else 1))[0]
                print(f"task {t}: best = {best[0]} ({best[1]['score']:.4g})")
            print(f"bench.json and figures in {args.out}/  [{r['seconds']} s]")
    elif args.cmd == "bench-kaggle":
        from . import bench as BN
        BN.kaggle_package(args.out, seed=args.seed, n_test=args.rows, quick=args.quick)
        print(f"Kaggle package in {args.out}/ (keep solution_*.csv private)")
    elif args.cmd == "onset":
        import json, os
        from . import onset as ON
        from . import onset_figs as OF
        os.makedirs(args.out, exist_ok=True)
        if args.raw:
            with open(args.raw) as f:
                res = json.load(f)
        else:
            res = ON.study(quick=args.quick)
            with open(os.path.join(args.out, "raw.json"), "w") as f:
                json.dump(res, f, indent=1)
        for p in OF.make_all(res, args.out):
            print(p)
    elif args.cmd == "emergence":
        import json, os
        from . import emergence as EM
        from . import emergence_figs as EF
        os.makedirs(args.out, exist_ok=True)
        if args.raw:
            with open(args.raw) as f:
                res = json.load(f)
        else:
            res = EM.compute_all(quick=args.quick)
            with open(os.path.join(args.out, "raw.json"), "w") as f:
                json.dump(res, f)
        ana = EM.analyze(res)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(ana, f, indent=1)
        for p in EF.make_all(res, ana, args.out, quick=args.quick):
            print(p)

    elif args.cmd == "navier":
        import json, os
        from . import ns_study as NS
        from . import ns_figs as NF
        if args.figs_only:
            plan = NS._plan(args.quick)
            R = NS.analyse(os.path.join(args.out, "raw"), plan); R["plan"] = plan; R["quick"] = args.quick
            with open(os.path.join(args.out, "results.json"), "w") as f:
                json.dump(R, f, indent=1, default=str)
        else:
            NS.run_all(args.out, quick=args.quick, procs=args.procs)
        for p in NF.make_all(args.out):
            print(p)

    elif args.cmd == "abc":
        import json, os
        from . import abc as ABC
        if args.figures_only:
            res = json.load(open(os.path.join(args.out, "results.json")))
        else:
            res = ABC.study(out=args.out, quick=args.quick, hits=args.hits)
        print(ABC.summary(res))
        from . import abc_figs
        abc_figs.make_all(res, os.path.join(args.out, "figs"))
    elif args.cmd == "pillai":
        from .pillai import study, summary
        r = study(args.out, quick=args.quick, workers=args.workers)
        print(summary(r))
        for key in ("H5", "H5_holdout", "H5_holdout2", "H5_holdout3"):
            h = r.get(key)
            if h:
                print(f"{key}: c <= {h['C']:,}: worst |obs - independent| {h['worst_abs_error']:.4f}, "
                      f"worst |obs - local| {h['worst_local_error']:.4f}, var/mean {h['top_var_over_mean']:.3f} "
                      f"(local model {h['top_var_over_mean_model']:.3f})" + (f", hold-out {'PASS' if h.get('passed_local') else 'FAIL'}" if 'passed_local' in h else ""))
    elif args.cmd == "turing":
        import json, os
        from . import turing as TU
        from . import turing_figs as TF
        os.makedirs(args.out, exist_ok=True)
        if args.raw:
            with open(args.raw) as f:
                res = json.load(f)
        else:
            res = TU.compute_all(quick=args.quick)
            with open(os.path.join(args.out, "raw.json"), "w") as f:
                json.dump(res, f)
        ana = TU.analyze(res)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(ana, f, indent=1)
        for p in TF.make_all(res, ana, args.out, quick=args.quick):
            print(p)

    elif args.cmd == "zetanuclear":
        import json, os
        from . import nuclear as ZN
        from . import nuclear_figs as ZF
        if args.raw:
            with open(args.raw) as f:
                res = json.load(f)
        else:
            res = ZN.run(cache=args.cache, out=args.out, quick=args.quick)
        ZF.all_figures(res, os.path.join(args.out, "fig"))
        with open(os.path.join(args.out, "results.md"), "w") as f:
            f.write(ZN.markdown(res))
        print(f"wrote {args.out}/results.json, results.md and figures zn01-zn08")
    elif args.cmd == "collatz":
        import json, os
        from . import collatz as CZ
        from . import collatz_figs as CZF
        os.makedirs(args.out, exist_ok=True)
        if args.raw:
            with open(args.raw) as f:
                res = json.load(f)
        else:
            res = CZ.run(quick=args.quick)
            res.update(CZ.run_extras(quick=args.quick))
            res["RES"] = CZ.run_resonance(quick=args.quick)
            res["R0_family"] = CZ.bound_check_family(res)
            res["RESC"] = CZ.run_resonance_c(quick=args.quick)
            with open(os.path.join(args.out, "raw.json"), "w") as f:
                json.dump(res, f)
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(CZ.summary(res), f, indent=1)
        for p in CZF.make_all(res, args.out):
            print(p)

    elif args.cmd == "hodge":
        import json
        from . import hodge_study as HS
        s = HS.run(args.out, quick=args.quick)
        print(json.dumps({k: v for k, v in s.items() if k != "k3"}, indent=1)[:4000])
        if args.figs:
            from . import hodge_figs as HF
            HF.make(args.out, args.figs)
        if s["checks_passed"] != s["checks_total"]:
            sys.exit(1)
    elif args.cmd == "he1":
        import json, os
        from . import emergence_he1 as H
        os.makedirs(args.out, exist_ok=True)
        if args.raw:
            with open(args.raw) as f:
                res = json.load(f)
        else:
            res = H.compute(quick=args.quick)
            with open(os.path.join(args.out, "raw.json"), "w") as f:
                json.dump(res, f)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(H.analyze(res), f, indent=1)
        print(os.path.join(args.out, "results.json"))
    elif args.cmd == "altermagnet":
        from . import altermagnet as AM
        AM.run(args.out, quick=args.quick, procs=args.procs)
        print(args.out + "/results.json")
    elif args.cmd == "emergence-theory":
        from . import emergence_theory as GT
        GT.run(args.out, quick=args.quick)
        print(args.out + "/results.json")
    elif args.cmd == "emergence-hierarchy":
        from . import emergence_hierarchy as GH
        GH.run(args.out, quick=args.quick, cache=args.cache)
        print(args.out + "/results.json")
    elif args.cmd == "emergence-hierarchy-paper":
        from . import paper_emergence_hierarchy as GHP
        GHP.build(args.results, args.out)
    elif args.cmd == "living-clocks":
        from . import living_clocks as LC
        LC.figures(LC.run(args.out, args.cache, quick=args.quick), args.out)
        print(args.out + "/results.json")
    elif args.cmd == "living-clocks-figs":
        from . import living_clocks as LC
        print(LC.figures_only(args.results, args.out))
    elif args.cmd == "brain-onset":
        from . import brain_onset as BO
        BO.run(args.cache, args.out, workers=args.workers)
        print(args.out + "/results.json")
    elif args.cmd == "brain-onset-figs":
        from . import brain_onset_figs as BOF
        BOF.build(args.results, args.out)
    elif args.cmd == "archives":
        from . import archives as ARC
        from . import archives_figs as ARF
        res = ARC.run(args.cache, args.out, quick=args.quick)
        import os as _o
        ARF.make(_o.path.join(args.out, "K2_archives.json"), args.out)
        print({k: res[k].get("pass") for k in ("P2", "P3", "P4", "P5")})
        print("P1 pass", res["P1_pass"], "P1g pass", res["P1g_pass"])
    elif args.cmd == "sleep-time":
        from . import sleep_time as STM
        STM.run(args.cache, args.g4cache, args.out, workers=args.workers)
        print(args.out + "/results.json")
    elif args.cmd == "ai-onset":
        from . import ai_onset as AIO
        if args.what == "train":
            AIO.run_train(args.family, args.out, args.procs)
        elif args.what == "bigbench":
            AIO.bigbench(args.data, args.out)
        else:
            AIO.pythia(args.data, args.out)
    elif args.cmd == "sleep-emergence":
        from . import sleep_emergence_data as SED
        from . import sleep_emergence as SEM
        SED.fetch(args.cache)
        if args.g5cache:
            from . import sleep_data as SD
            SD.fetch(args.g5cache)
        SEM.run(args.cache, args.g5cache, args.out, args.workers, tuple(args.parts.split(",")))
        print(args.out)
    elif args.cmd == "sleep-emergence-figs":
        import json as _j
        from . import sleep_emergence_figs as SEF
        SEF.figs(_j.load(open(args.results)), args.out)
    elif args.cmd == "sleep-time-figs":
        from . import sleep_time_figs as STF
        STF.build(args.results, args.out)
    elif args.cmd == "geo-fetch":
        from . import geo_data as GD
        GD.fetch_boundaries(args.cache)
        if args.only in ("rain", "all"):
            GD.fetch_rain(args.cache)
        if args.only in ("lights", "all"):
            GD.fetch_lights(args.cache)
    elif args.cmd == "monsoon":
        from . import monsoon as MO
        MO.run(args.cache, args.out)
        print(args.out + "/GE1_monsoon.json")
    elif args.cmd == "citylights":
        from . import citylights as CL
        CL.run(args.cache, args.out)
        print(args.out + "/GE1_citylights.json")
    elif args.cmd == "geo-figs":
        from . import geo_figs as GFG
        GFG.build(args.cache, args.monsoon, args.city, args.citydir, args.out)
    elif args.cmd == "emergent-gravity":
        from . import emergent_gravity as EG
        EG.run(args.out, quick=args.quick, cache=args.cache)
        print(args.out + "/results.json")
    elif args.cmd == "gravity-onset":
        from . import gravity_onset as GO
        GO.run(args.out, quick=args.quick, procs=args.procs, only=args.only)
        print(args.out + "/results.json")
    elif args.cmd == "gravity-onset-figures":
        from . import paper_gravity_onset as GOP
        print(GOP.build(args.results, args.out))
    elif args.cmd == "emergent-gravity-paper":
        from . import paper_emergent_gravity as EGP
        EGP.build(args.results, args.out)
        print(args.out)
    elif args.cmd == "emergence-theory-paper":
        from . import paper_emergence_theory as GP
        GP.build(args.results, args.out)
        print(args.out)
    elif args.cmd == "emergence-paper":
        from . import paper_emergence as PE
        for p in PE.build(args.he1, args.real, args.out):
            print(p)
    elif args.cmd == "emergence-real":
        import json, os
        from . import emergence_real as ER
        from . import emergence_real_figs as ERF
        os.makedirs(args.out, exist_ok=True)
        if args.raw:
            with open(args.raw) as f:
                res = json.load(f)
        else:
            res = ER.run(args.cache, args.sessions)
            with open(os.path.join(args.out, "raw.json"), "w") as f:
                json.dump(res, f)
        slim = {k: v for k, v in res.items() if k != "firefly_intervals"}
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(slim, f, indent=1)
        for p in ERF.make_all(res, args.out):
            print(p)

    elif args.cmd == "creative":
        from . import creative as CR
        CR.build(out=args.out, quick=args.quick, only=args.only)

    elif args.cmd == "manifolds":
        import json, os
        from . import manifolds as MF
        os.makedirs(args.out, exist_ok=True)
        res = MF.run_all(quick=args.quick)
        with open(os.path.join(args.out, "M_manifolds.json"), "w") as f:
            json.dump(res, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        if not args.quick:
            MF.figure(res, os.path.join(args.out, "fig12_manifold_tests.png"))
        print(args.out)
    elif args.cmd == "atlas2":
        from .atlas2 import build as build2
        build2(args.out, upto=args.upto)
    elif args.cmd == "atlas3":
        from .atlas3 import build as build3
        build3(args.out, upto=args.upto, work=args.work)
    elif args.cmd == "atlas":
        from .atlas import build
        build(args.out, quick=args.quick)
    elif args.cmd == "turbulence":
        from .turbulence import run as TR
        if args.quick:
            TR.quick(args.out)
        else:
            TR.full(args.work, args.out, figures_only=args.figures_only)
    elif args.cmd == "meaning":
        import json
        from . import meaning as MN, meaning_figs as MF
        R = json.load(open(args.raw)) if args.raw else MN.run(args.out, quick=args.quick)
        MF.build(R, args.out)
        bad = [k for k, ok in R["checks"].items() if not ok]
        print("checks:", "ALL OK" if not bad else f"FAILED {bad}")
        if bad:
            raise SystemExit(1)
    elif args.cmd == "gallery":
        from .explained import build as build_gallery
        build_gallery(args.out)
    elif args.cmd == "satphase":
        import json, os
        from . import satphase_run as SR
        os.makedirs(args.out, exist_ok=True)
        if args.raw:
            with open(args.raw) as f:
                res = json.load(f)
        else:
            res = SR.compute_all(quick=args.quick)
            with open(os.path.join(args.out, "raw.json"), "w") as f:
                json.dump(res, f)
        ana = SR.analyze(res)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(ana, f, indent=1)
        for line in SR.summary_lines(ana):
            print(" -", line)
        if not args.no_figs:
            from . import satphase_figs as SF
            for p in SF.make_all(res, ana, args.out):
                print(p)


if __name__ == "__main__":
    main()
