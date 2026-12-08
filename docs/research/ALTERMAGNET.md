# Study AM1: altermagnets as emergent clocks

Run: `nprime altermagnet --out am1/` (about 25 minutes on 4 cores; `--quick` about 20 s). Module
`nprime/altermagnet.py`, figures `nprime/altermagnet_figs.py`, tests `tests/test_altermagnet.py`,
results `docs/results/AM1_altermagnet.json`, figures `docs/results/altermagnet/`, paper draft
`docs/paper/altermagnet-clocks/`.

## Questions
1. Does d-wave altermagnetic spin order pass the one-nat emergence test (emergence paper), and does the
   altermagnetism change it compared with the parent antiferromagnet?
2. Is there an emergence hierarchy: spin order first, spin-split bands second?
3. How many distinguishable instants (quantity of time, flagship paper) can a magnon clock tell, and
   does the chiral magnon splitting change it?

## Model
Square lattice, checkerboard Neel order, J1 = 1 (AF), diagonal J2 = -0.1 with sublattice anisotropy
J2(1 +- delta) (delta = 0.5 altermagnet, 0 antiferromagnet), easy axis K = 0.2, classical unit spins.
Electrons: t = 1, t' = 0.3 (1 +- eta), s-d exchange J_sd = 1, filling 1/4, T_el = 0.25.

## Results
| | result | status |
|---|---|---|
| spin waves | omega_+ - omega_- = -8 S J2 delta sin kx sin ky; matches real-space linearised LL to 3e-14 | proven / checked |
| thermodynamics | harmonic free energy moves only at O((A-B)^2): 5e-4 of 2.87 at delta = 0.5 | proven |
| one-nat test | C(m_s) extensive below T_c ~ 0.86-0.92, bounded above; one-nat temperature 1.51 J1 in both models; C(AM)/C(AFM) in 0.91-1.18 at all 45 points, no trend | numerical |
| level 2 | Phi2 (q = 0 d-wave spin order of the Fermi sea) copies m_s: corr 0.985-0.9999, C ratio 0.88-1.03 for N >= 64; not a second emergent level | numerical |
| readout | uniform band readout carries 0.97-1.03 of the Neel-sign (twin) information in the AM, 0 in the AFM | numerical |
| AFM clock | snapshot of two degenerate modes: N_T max = sqrt(2Q) within 1-3% (Q = 30-3000) | numerical, law heuristic |
| AM clock | chiral beat = second hand (vernier); best N_T 8.9, 22.5, 47, 106, 218 at Q = 30-3000 vs 8.0-78 AFM; exponent 0.67 vs 0.50 | numerical |
| vernier law | N_T ~ sqrt(2Q min(pi Q r^2/4, 1/r)), r* = (4/pi Q)^(1/3); within 0.77-1.4 of exact | heuristic |
| MnTe | r = 2/33 (Liu et al. 2024): gain 1.0x at Q = 300, 1.4x at 1000, 2.25x at 3000; optimal Q ~ 5.7e3 | prediction |

## Prior work credited
Smejkal, Sinova, Jungwirth PRX 2022 (two papers); Smejkal et al. PRL 131, 256703 (2023, chiral magnons
RuO2); Liu et al. arXiv:2408.16490 (MnTe INS splitting); Liu et al. arXiv:2605.14124 (switchable
chirality); Jost et al. arXiv:2501.17380 (RIXS); Krempasky et al. Nature 2024; Sears et al.
arXiv:2601.04303 (FeF2); Hiraishi et al. 2024 and Kessler et al. 2024 (RuO2 order contested); Gohlke et al.
PRL 2023; Denisov and Zutic arXiv:2610.09035 (magnon pseudospin precession); Kim, Tiberkevich, Slavin PRL
2008 (auto-oscillator linewidth).

## Limits and next
Classical spins, 2D with easy axis, driven constant-amplitude modes, Monte Carlo noise ~10%. Next: free
decaying modes (amplitude record), many-k wavepackets as multi-hand verniers, a 3D NiAs MnTe model with
the published exchange constants, and the intrinsic MnTe magnon linewidth when it is measured.
