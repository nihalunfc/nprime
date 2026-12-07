# Phase 7H: Harish-Chandra's tools at work on the primes of the modular surface

`nprime harish --out harish/` (nprime/harish.py, about 4 minutes on 4 cores for T = 60,000; `--quick` = T 3,000).
Results: [docs/results/P7H_harish_chandra.json](../results/P7H_harish_chandra.json).

## Question

Harish-Chandra (1923-1983) built the harmonic analysis of semisimple Lie groups: the Plancherel formula, the
c-function, spherical functions, and (with Itzykson and Zuber) the HCIZ integral. Which of these are under-used in
physics and data, and can they give a concrete new computation tied to the primes?

## Literature map (what is already used, and where)

| Tool | Already used in | Status |
|---|---|---|
| Plancherel measure r tanh(pi r) of SL(2,R) (c-function \|c(r)\|^-2) | Selberg trace formula, Weyl law of hyperbolic surfaces, quantum chaos on billiards (Hejhal, Aurich-Steiner), hyperbolic lattices in circuit QED (Kollar et al. 2019; Boettcher et al. 2020; Maciejko-Rayan 2021) | well used |
| c-function as a scattering amplitude (Gindikin-Karpelevich) | Calogero-Moser-Sutherland models, Heckman-Opdam theory | well used in integrable systems |
| Spherical functions / spherical transform | heat kernels on H^n and SPD matrices, Gaussian processes on hyperbolic spaces (Azangulov et al. 2023), hyperbolic ML | in use, growing |
| HCIZ integral | random matrices, spherical integrals (Guionnet-Maida), matrix models, lattice gauge theory, low-rank inference | well used |
| Selberg trace formula for PSL(2,Z) with arithmetic input (class numbers) | Prime geodesic theorem (Iwaniec 35/48, Luo-Sarnak 7/10, Soundararajan-Young 25/36, Kaneko 2026 9/13); arithmetic quantum chaos (Bogomolny-Georgeot-Giannoni-Schmit 1992) | theory deep; **exact numerics of the explicit formula rare** |

The last row is where we found room: the theory is complete, but we found no published computation that takes the
exact class-number data and reads the quantum spectrum and the Riemann zeros back out of it term by term.

## Method

Every hyperbolic conjugacy class of SL(2,Z) with trace t is a class of binary quadratic forms of discriminant t^2 - 4.
We enumerate all Gauss-reduced forms (a, b, c) (imprimitive included) using a smallest-prime-factor sieve to list the
divisors of (D - b^2)/4, and sum log((b + sqrt D)/2|a|) over them. Around a cycle these weights add to the regulator,
so the total is the von Mangoldt-weighted count c(t) = sum over classes of log N(P0). An independent cycle walk
(`classes_bruteforce`) agrees for every t <= 60 to 1e-9. psi_Gamma(x) is then exact to x = 3.6e9 (T = 60,000;
1.52e9 reduced forms; 237 s on 4 cores).

## Results

1. **Prime geodesic theorem, exact to 3.6e9.** psi(x)/x = 1.0000367 at x = 3.6e9.
2. **The explicit formula, term by term.** E(u) = (psi(e^u) - e^u)/e^(u/2) is fitted by B + sum_j
   [a_j 2Re(e^{i r_j u}/s_j) + b_j 2Im(...)] with the 50 LMFDB Maass forms. Prediction a_j = 1, b_j = 0.
   For the first 8 forms a_j = 1.007, 1.006, 1.009, 1.018, 1.031, 1.013, 0.959, 0.987 and |b_j| <= 0.05.
   Close pairs (19.42/19.48, 23.20/23.26) are not resolved by the data range, as expected.
3. **Blind recovery.** The Fourier transform of E(u) peaks at r = 9.535, 12.169, 13.767, 14.369, ... against the
   true 9.5337, 12.1730, 13.7798, 14.3585. The quantum energies of the modular surface are heard in class numbers.
4. **Riemann zeros as resonances (the unexpected finding).** After subtracting B and the 50 Maass waves with
   coefficient 1 (nothing fitted), the residual has peaks at r = gamma_k/2 = 7.067, 10.511, 12.505, 15.212, 16.468,
   18.793: half the imaginary parts of the Riemann zeros. Theory: Z(s) of PSL(2,Z) vanishes at s = rho/2, the
   poles of the scattering determinant, so psi contains sum_rho x^{rho/2}/(rho/2), of size x^{1/4}. Measured
   amplitude / predicted = 0.978, 0.965, 1.063, 0.893, 1.017, 1.049; phase errors 0.0, -0.4, 1.9, -2.2, -0.3, 9.5
   degrees; signal 12-30 times the control level at frequencies where nothing is expected. A free least-squares
   coefficient on all 40 zeros is not determined (the x^{1/4} terms are 1/100 of the noise in amplitude): the
   windowed Fourier test is what finds them.
5. **A bias: psi_Gamma(x) - x averages -2 sqrt(x), and why.** B = -2.003 +- 0.020 (block scatter), stable in every
   range from 1e3 to 3.6e9. *Derivation (v1.1).* The trace formula for a group with one cusp contains the term
   (h(0)/4) Tr(I - Phi(1/2)) (Iwaniec, Spectral Methods, Thm 10.2). For PSL(2,Z), phi(s) = sqrt(pi) Gamma(s-1/2)
   zeta(2s-1)/(Gamma(s) zeta(2s)) and phi(1/2) = -1 (the Gamma pole and the zeta(2s) pole cancel; zeta(0) = -1/2).
   With the test function g(u) = 2 sinh(|u|/2) on |u| <= log x, which turns the hyperbolic side into psi_Gamma(x),
   h(0) = 8(cosh(log x / 2) - 1) ~ 4 sqrt(x). Moving the term to the spectral side gives -(1/4)(1 - (-1)) 4 sqrt(x)
   = -2 sqrt(x). The other terms give no sqrt(x): the identity (Harish-Chandra Plancherel) and elliptic terms are
   O(log x), the digamma term is O(1), and the scattering integral has no singularity on Re s = 1/2 (its nearest
   poles, s = rho/2, give the x^{1/4} resonances of result 4). So **B = -(1 - phi(1/2)) = -2**; for a group with several cusps the same argument gives
   B = -(#cusps - Tr Phi(1/2)).
   *Second route.* Integrate once: psi1(x) = int_0^x psi_Gamma. The same term becomes B x^{3/2}/(3/2) = -(4/3) x^{3/2},
   while the Maass terms shrink to 2/r^2. Measured: -1.33393 (block error 0.0002) against -4/3 = -1.33333, i.e.
   B = -2.0009. *Arithmetic form.* Equivalently sum_{n<=N} c(n)/(2 sqrt(n^2-4)) = N - log N + O(1); fitted log
   coefficient -0.984. Status: derivation is the standard sharp-cutoff argument (a rigorous version needs the usual
   smoothing), confirmed numerically by two routes.
6. **Negative results.** (a) 50 Maass waves explain only 12% of the variance of E(u) (resid std 1.334 vs 1.419):
   the infinitely many higher forms dominate, as the Weyl law predicts, so no finite truncation predicts the count
   well. (b) Free regression on the zeta part fails (coefficient -0.24 with error larger than 1); only the windowed
   coefficient at fixed frequencies detects it.

## Status labels

Proven background: Selberg trace formula, prime geodesic theorem, zeros of Z(s) at rho/2.
Numerical (new here, as far as checked): exact psi_Gamma to 3.6e9 from reduced forms; term-by-term check of the explicit
formula; the Riemann zeros read out of class numbers with amplitude and phase; B = -2.00.
Derived and confirmed (v1.1): B = -(1 - phi(1/2)) = -2. Open: test B = -(cusps - Tr Phi(1/2)) on congruence groups; higher zeros (needs larger T or Maass forms beyond r = 35).
