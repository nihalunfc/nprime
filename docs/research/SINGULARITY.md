# Study S2: density is not order (singularity structure)

Question (nihal, 2026-12-08): what is the structure of a singularity; is the densest structure the lowest-entropy one;
can this be tested on the densest objects; what still works where the usual rules break? Follow-up: what is the
boundary between dense and ordered, and how do we tell them apart?

Run: `nprime singularity --out DIR [--paper docs/paper/singularity/figs]` (~2 min; `--quick` ~10 s).
Numbers: `docs/results/S2_singularity.json`. Paper: `docs/paper/singularity/` (draft v0.1).

## Measure
Order deficit dS = S_max(M,R) - S, order depth D = log10(S_max/S), with
S_max = max(black-body radiation of energy Mc^2 in the same volume, S_BH(M) = 4 pi G M^2 / hbar c).
Density axis = compactness C = GM/Rc^2. Order axis = D.

## Results
| object | S per baryon (k_B) | C | order depth | label |
|---|---|---|---|---|
| 1 kg water | 0.47 | 1e-26 | 4.7 | established |
| Sun (n=3 polytrope) | 17.4 | 2.1e-6 | 18.7 | model |
| white dwarf Sirius B | 0.90 | 2.7e-4 | 20.0 | model |
| neutron star 1e9 / 1e8 / 1e6 K | 6.2e-3 / 6.2e-4 / 6.2e-6 | 0.17 | 22.3 / 23.3 / 25.3 | model |
| black holes | 9e20 to 6e29 | 1/2 | 0 (spin keeps ~13%) | established |
| universe, radiation | 1.15e10 | | 32.5 vs de Sitter horizon | model |
| universe today incl. SMBHs | | | 18.0 | model |

1. Squeezing orders matter (Pauli): s = pi^2 kT/(p_F v_F). Cold neutron star = lowest entropy per baryon on the ladder.
2. The horizon flips it: entropy per baryon jumps ~26 decades, order depth 0. Boundary = horizon (C=1/2);
   Buchdahl 4/9 is the last static matter (proven).
3. Two minima: matter's (cold neutron star) and gravity's (smooth early universe; A_s = 2.10e-9, Penrose 10^123).
4. NICER + GW170817: measured C = 0.12-0.25; P(C>1/3) = 2e-4 for J0740+6620 only.
5. GWTC-4, 167 BBH: median area ratio 1.51 (min 1.13, GW150914 1.57), all within Hawking's radiation limit,
   median dS/S_initial = 0.50, total 2.3e82 k_B. Consistency check only (catalog final masses come from GR fits);
   direct tests: Isi+2021 (97%), GW250114 (LVK 2025).
6. EHT: Sgr A* predicted 51.0-53.3 uas vs ring 51.8 +- 2.3; delta = -0.04/-0.08 (Keck/VLTI); M87* delta = -0.01 +- 0.17.
7. Bianchi IX toward the singularity: BKL map (= Gauss continued-fraction map) holds to 1.1e-9 over 137 bounces,
   constraint 2e-9; Gauss-Kuzmin to 8e-4; Lyapunov pi^2/(6 ln 2) = 2.3731 to 0.03%.
8. ln s_n ~ 0.62 n: about 8 Kasner epochs fit between the Hubble and Planck lengths (model).
9. LQC: rho_c = 0.41 rho_Pl (gamma = 0.2375), bounce (model).

What still works at a singularity: M, J, Q; the area law; the holographic bound; continued-fraction arithmetic.
