# Independent checks: "Does motion make time, or does time make motion?" (v2.0 → v2.1)

Written for the 8 December 2026 review (`docs/reviews/final-six/origin-of-time.md`). No script imports the
`nprime` package. Run with `python3 -I <script>` from this directory, one thread (`OMP_NUM_THREADS=1`).

| Script | Checks | Output |
|---|---|---|
| `check_counts.py` | Record-clock N_T built from the explicit joint law of (t, last record); union-of-records sufficiency by brute force; 64-clock and 8-clock counts; submultiplicativity; XOR and Bell-phase examples; g/c² | `check_counts.out`: N_T = 19.5009, 150.64, 847.84 (product 2.09e10, 3.66e82); brute force equals union formula to 1e-10; Bell χ = ln 2, Bell-basis measurement e^I = 1.36 (so e^χ = 2 is only a bound); XOR count 1.9917 with an odd number of instants |
| `check_motion.py` | Own seriation (nearest-neighbour walk), entropy-only ranking, periodic loop; own 8-body integrator: Jacobi time, Lagrange–Jacobi, convexity; 12-run ensemble with new seeds | `check_motion.out`: periodic closure 1.000, cyclic τ 1.000; ensemble 12/12 both sides grow (paper 23/24); gas τ 0.77 for this seed (see next) |
| `gas_seeds.py` | Seriation over 20 seeds at the study sizes | `gas_seeds.out`: exact in 17/20; in 3 the end-finding rule starts mid-line (τ 0.52–0.72) |
| `jacobi_seed7.py` | Study's initial data (seed 7) with the independent integrator, 2000/4000/8000 samples per side | `jacobi_seed7.out`: 1.28e-4 / 3.20e-5 / 8.0e-6 (paper 3.2e-5; error ∝ step², i.e. sampling error); C_S 0.348 → 0.979, 1.042 |
| `check_ladder.py` | Ladder S/baryon and order depth, universe radiation entropy, S_BH of baryons, de Sitter entropy, D = 32.5 and 18.0, NS compactness MC, EHT shadows, LQC ρ_c, Kerr fraction | `check_ladder.out`: all table entries reproduced to the printed digits |
| `check_gwtc.py` | Area ratio at catalogue medians, two final-spin fits, and with χ_f = 1 | `check_gwtc.out`: 167/167 > 1, median 1.52 (paper 1.51); with χ_f = 1 none would show an increase |
| `check_bkl.py` | Own Wainwright–Ellis Bianchi IX (constraint preservation checked in sympy), BKL map; Gauss–Kuzmin and Lévy/Lyapunov from exact continued fractions | `check_bkl.out`: 60 transitions, max error 1.9e-9, constraint 2e-9; Gauss–Kuzmin 9.5e-4; Lyapunov 2.3733 vs 2.3731; epoch slope 0.52 (paper 0.62) → 9.5 epochs (paper ~8) |
