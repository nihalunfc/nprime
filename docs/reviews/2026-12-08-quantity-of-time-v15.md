# Verification record: "How much time is there?" v1.5 (2026-12-08)

Two passes on the combined flagship draft v1.5 (main.tex, 46 pp; short.tex, 4 pp).
Pass 1 recomputes the key numbers with independent code
(`quantity-checks/check_v15.py`, output `check_v15.json`). Pass 2 is a hostile-referee read.

## Pass 1: numbers recomputed

| Claim in paper | Paper value | Independent value | Verdict |
|---|---|---|---|
| Random-tick clock, E ln N_T = H_d - 1 (d = 2, 5, 20) | 0.5, 1.2833, 2.5977 | 0.4991(4), 1.2834(4), 2.5978(3) | agrees |
| Haar clock state, ln d - Q_d (d = 4, 16) | 0.30296, 0.39186 | 0.30209(66), 0.39279(48) | agrees (1.3 and 1.9 sigma) |
| Ideal clock, 2Q_d - ln d | closed form | quadrature, error < 1e-9 for d <= 512 | agrees |
| N_T/d -> e^{2(gamma-1)} = 0.4293 | 0.4293 | 0.42931 | agrees |
| Unbiased counter F(0) | 1.14218 (continuum) | 1.14205 (discrete grid) | agrees |
| Price for N_T = 2 | 29.1 nats | 29.13 | agrees |
| Counter offset at large drift | ~0.37 | 0.368 | agrees |
| Unruh horizon area per two instants | 116 l_P^2 | 116.5 | agrees |
| Sandwich: proper vs coordinate count | 1.254 / 1.134 | 1.2541 / 1.1341 | agrees |
| Free-energy price ln N_T <= <F - F_eq>/kT | never violated | 0 violations; max ratio 0.9999 | agrees |
| Quantum record law e^E = 1 + Np (N=1000, p=0.1) | 101 | 100.83 | agrees |
| Dephasing law e^E - 1 ~ 2 Gamma t | linear | within 3% | agrees |
| Resonator P1, ratio to 2Q | 1 | 1.0 | agrees |
| Circadian P6, sqrt(pi T tau_c) | 22.8, 72 | 22.84, 72.2 | agrees |

The v1.1 checks (`check_q1.py`) cover sections whose code is unchanged and were not rerun.

## Pass 2: referee read, what changed

- Quantum price of an instant: the paper now says a coherent clock may pay "possibly as little as order N_T ln N_T". This is a bound with an achievability argument, not a proven minimum.
- Factor two in the ideal quantum clock: it is presented as traced to the Born rule reading both ket and bra. This is an interpretation, and it is labelled as one.
- Prime-clock forecast P9: the 1e10 and 1e11 exact values were computed after registration. The 1e12 value comes from an independent code. The text now says the forecast "has held at every height computed since".
- Free-energy price: the median slack depends on the ensemble, so the paper only states "never violated, within 2% in the tightest cases".

## For specialists (needs expert reading)

- A proof that the quantum price is order N_T ln N_T.
- Whether the caesium efficiency above the classical TUR ceiling (eta = 1.61) has a clean coherent-clock bound.
- The prime limit e^{gamma-1} is conditional on Hardy-Littlewood together with a second-moment bound.
