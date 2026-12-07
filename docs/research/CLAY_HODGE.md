# Clay study: the Hodge conjecture, checked by exact counting on Fermat varieties

Code: [`nprime/clay_hodge.py`](../../nprime/clay_hodge.py) (`run(out, quick=False)`). Test: [`tests/test_clay_hodge.py`](../../tests/test_clay_hodge.py). The full run takes about 3.7 minutes on one core and writes figures `h01`–`h07` and `clay_hodge.json` (every number quoted below). The quick run takes about 7 seconds.

**This study does not solve, prove or disprove the Hodge conjecture.** It uses exact integer arithmetic to count Hodge classes on the standard test examples, reproduces the published values, and records one pattern that we did not find in print.

Labels: **Proven** (a published theorem), **Exact** (computed here with no error over the stated range), **Reproduction** (an exact computation that matches a published value), **Open** (nobody knows), **New observation** (an exact count, not a proof).

## 1. The question in one paragraph

On a smooth projective complex variety X of dimension n = 2k, a *Hodge class* is a rational cohomology class in H^{2k}(X, Q) that lies in the middle piece H^{k,k} of the Hodge decomposition. Every algebraic subvariety of codimension k gives a Hodge class. The Hodge conjecture says that the converse also holds: every Hodge class is a rational combination of classes of subvarieties. The conjecture is **Proven** for k = 1 (Lefschetz (1,1) theorem, 1924), so it holds for all surfaces. It is **Open** in general from fourfolds (codimension-2 cycles) upwards.

## 2. Method

**Hypersurface Hodge numbers (Exact).** For a smooth degree-d hypersurface X in P^{n+1}, Griffiths' residue theory gives H^{p,q}_prim(X) ≅ R_{(q+1)d-(n+2)}, where R is the Jacobian ring. Its Hilbert series is ((1 - t^{d-1})/(1 - t))^{n+2}. We expand this polynomial exactly and add 1 to h^{k,k} for the hyperplane class.

**Fermat varieties (Exact).** X_m^n is x_0^m + … + x_{n+1}^m = 0. Its primitive middle cohomology splits into one-dimensional eigenspaces, indexed by characters a = (a_0, …, a_{n+1}) with 1 ≤ a_i ≤ m−1 and Σa_i ≡ 0 (mod m). There are ((m−1)^{n+2} + (−1)^n (m−1))/m of them. The eigenspace of a lies in H^{p,q} with q + 1 = Σa_i/m. For n = 2k, it consists of Hodge classes exactly when

  Σ_i ⟨t·a_i/m⟩ = k + 1 for every t coprime to m  (Weil, Katz, Ogus, Shioda).

Because every eigenspace is a line, the dimension of the space of primitive Hodge classes equals the number of such *Hodge characters*. The test is pure integer arithmetic: Σ_i (t·a_i mod m) = (k+1)·m. We enumerate sorted tuples, which is enough because the conditions do not depend on order, and weight each one by its number of distinct orderings. The t = 1 condition fixes the last entry. The loops are compiled with numba. For small m, a brute-force loop over all tuples gives the same counts (surfaces m ≤ 8, fourfolds m ≤ 6).

**Classification of Hodge characters (all permutation-invariant):**

* **pairs.** The indices split into pairs with a_i + a_j = m. These are classes of linear subspaces and their intersections, so they are algebraic (Shioda 1979, Ran 1980).
* **pair + surface (n = 4).** The character contains one pair, and the remaining four entries form a non-pair Hodge character of the Fermat surface. They automatically do: ⟨x⟩ + ⟨−x⟩ = 1.
* **3+3 split (n = 4).** There is no pair, but a = (b_0, b_1, b_2 | c_0, c_1, c_2) where (b_0, b_1, b_2, −Σb) and (c_0, c_1, c_2, −Σc) are both Hodge characters of the Fermat surface. This is case P2 of Shioda's inductive structure.
* **residual.** None of these one-step reductions applies.

The pair + surface and 3+3 split classes are algebraic, because surface Hodge classes are algebraic (Lefschetz) and Shioda's inductive structure (Shioda–Katsura 1979; Shioda 1979) carries products of algebraic classes on X_m^r × X_m^s to X_m^{r+s}. Residual classes need a deeper argument, such as Shioda's condition P_m (quasi-decomposability in a semigroup) or Aoki's cycles. For some m, Shioda's programme is known to fail.

## 3. Results

### 3a. Hypersurface Hodge numbers (Exact, Reproduction): figure h01

| variety | middle Hodge numbers | check |
|---|---|---|
| K3 quartic surface (n=2, d=4) | 1, 20, 1 | h^{1,1} = 20 ✓ |
| cubic surface (n=2, d=3) | 0, 7, 0 | ρ = 7 (blow-up of P² in 6 points) ✓ |
| quintic threefold (n=3, d=5) | 1, 101, 101, 1 | h^{2,1} = 101 ✓ |
| cubic fourfold (n=4, d=3) | 0, 1, 21, 1, 0 | h^{2,2} = 21 ✓ |
| sextic fourfold (n=4, d=6) | 1, 426, 1752, 426, 1 | |

For all n ∈ {1, 2, 3, 4, 6} and d ≤ 12 (60 cases), every Hodge row is symmetric (h^{p,q} = h^{q,p}). In every case, the Euler characteristic computed from the Hodge numbers equals the classical formula χ = ((1−d)^{n+2} − 1)/d + n + 2.

### 3b. Fermat surfaces: Picard numbers (Reproduction): figures h02–h04

The Picard number is ρ(X_m^2) = 1 + #(Hodge characters). It was computed exactly for every m ≤ 200.

* **Every published value matches:** ρ = 7, 20, 37, 86, 91, 176, 217, 271, 397 for m = 3, 4, 5, 6, 7, 8, 9, 11, 13. Sources: Mizukami 1975 (m=4); Schütt–Shioda–van Luijk 2010 (m = 5, 7, 11, 13); Aoki 1983 / Shioda 1982, as quoted in later papers (m = 6, 8, 9).
* The number of pair-type characters plus 1 equals the rank of the lattice spanned by the lines, **3(m−1)(m−2) + 1 + [m even]**, for every m ≤ 200 (Aoki–Shioda 1983; Degtyarev 2013 quotes this formula).
* **Exceptional (non-pair) Hodge classes exist exactly when m > 4 and gcd(m, 6) > 1.** This holds for every m ≤ 200 and reproduces Shioda's theorem that lines span NS(X_m^2) ⊗ Q iff m ≤ 4 or gcd(m, 6) = 1 (Shioda 1982). **Every prime m gives zero.**
* For m = 2p (p prime, p ≥ 11, m ≤ 200), the exceptional count is exactly 24(m−2). For m = 3p (p ≥ 11), it is exactly 8(m−3). It differs for m = 10, 14, 15 and 21. These are the leading correction terms (24m − 47)·[2|m] and (8m − 24)·[3|m] of the closed Picard-number formula of Aoki (1983), as tabulated by Heijne (arXiv:1212.5006). **Reproduction.**
* ρ = h^{1,1} (a "maximal" Picard number) only for m ∈ {2, 3, 4, 6}. For m = 6, every (1,1)-character is Hodge, because the only units mod 6 are ±1. This matches Beauville (2014, arXiv:1310.3402): among Fermat surfaces of degree ≥ 5, only the sextic is maximal.
* Example values: ρ(X_12^2) = 644 (lines give 332), ρ(X_30^2) = 5630, ρ(X_200^2) = 123824, against h^{1,1}(X_200^2) = 5,253,800.

### 3c. Fermat fourfolds (Exact, m ≤ 150): figures h05, h06

| m | primitive classes | Hodge characters | pairs | pair+surface | 3+3 split | residual |
|---|---|---|---|---|---|---|
| 5 | 820 | 400 | 400 | 0 | 0 | 0 |
| 6 | 2605 | 1751 | 1001 | 720 | 30 | 0 |
| 12 | 147631 | 52991 | 15101 | 34320 | 3570 | 0 |
| 25 | 7644120 | 185280 | 182400 | 0 | 0 | 2880 |
| 33 | 32537632 | 557600 | 446720 | 100800 | 7200 | 2880 |
| 36 | 51062935 | 1923971 | 589901 | 907680 | 357270 | 69120 |
| 150 | 72950177245 | 68327111 | 48628361 | 15307920 | 3883950 | 506880 |

* **Prime m (all primes ≤ 150) and m = 4:** every Hodge character is of pair type. This reproduces Shioda (1979) and Ran (1980): the cohomology ring is generated by linear subspaces, so the Hodge conjecture holds. **Reproduction of a Proven result.**
* **m ≤ 24:** residual = 0. This is consistent with Shioda's theorem that the Hodge conjecture holds for X_m^n whenever m ≤ 20 (Shioda 1979, condition P_m checked by hand), and with da Silva's computer check of P_21 and P_27. Here residual is also 0 at m = 21 and 27.
* The first residual classes appear at **m = 25**: 2880 characters, 4 up to order, for example (1, 6, 11, 16, 20, 21). The Hodge conjecture for X_25^n is nonetheless **Proven** (Aoki 1987, m = p²). Da Silva notes that P_25 fails.
* **m = 33:** residual = 2880, for example (1, 4, 16, 22, 25, 31). This is consistent with da Silva (2021): P_33 is false, so Shioda's method fails there.
* There are 62 values of m ≤ 150 with residual > 0. The smallest are 25, 32, 33, 35, 36, 39, 40, 42, 44, 45. Many composite m have residual 0, including 49 = 7² and 121 = 11², but not 25 = 5².
* ρ-type maximality (Hodge = h^{2,2} − 1) holds only for m ∈ {2, 3, 4, 6}, as for surfaces.

**New observation (exact count, not a proof).** For every m ≤ 199 coprime to 6 (66 values), the number of residual Hodge characters of X_m^4 is

  **144·(m − 5) if 5 | m and m > 5, and 0 otherwise.**

So among m coprime to 6, only multiples of 5 carry Hodge classes that one-step reductions do not reach. The 12 non-zero values are 25 → 2880, 35 → 4320, …, 185 → 25920. Every such character has six distinct entries, and the number of sorted tuples is (m−5)/5. We did not find this count in the papers we checked. It is consistent with da Silva's announced theorem (2021 preprint) that the Hodge conjecture holds for X_m^4 with gcd(m, 6) = 1, which needs extra arguments exactly for these classes. A likely explanation is Aoki's "exceptional" cycles attached to the prime 5, but **we have not proved the formula**: it is an exact pattern over 66 values of m. For m divisible by 2 or 3, the residual counts are irregular. For example, among m = 3p ≤ 150 only p = 11 and p = 13 give non-zero values (33 → 2880, 39 → 8640), and among m = 2p only 62 = 2·31 does (4320).

### 3d. The Hodge fraction: figure h07

The share of primitive middle classes that are Hodge decays roughly like 3/m for Fermat surfaces. For primes it is exactly 3(p−1)(p−2)/((p−1)(p²−3p+3)). For fourfolds the share is about 7×10⁻⁴ at m = 150. A **very general** hypersurface of the same degree (surfaces with d ≥ 4, fourfolds with d ≥ 3) has **no** primitive Hodge classes at all. For surfaces this is the Noether–Lefschetz theorem; in higher dimensions it is the analogous Hodge-theoretic statement for very general hypersurfaces. So the Hodge conjecture says nothing new for generic hypersurfaces. Fermat varieties are the special, highly symmetric test cases where Hodge classes are plentiful, which is why they are the classical testing ground.

## 4. What this does and does not say

* It **does** reproduce, exactly and independently, the known Picard numbers and line-lattice ranks of Fermat surfaces, Shioda's "gcd(m,6) = 1 or m ≤ 4" criterion, and the pair-only structure for prime m in dimensions 2 and 4. That last point is the link to primes: for prime degree, every Hodge class on a Fermat surface or fourfold is a combination of linear subspaces.
* It **does** locate, exactly, the fourfold Hodge classes that the simplest inductive arguments miss, and it finds a clean formula for them when m is coprime to 6.
* It **does not** prove that any residual class is algebraic or non-algebraic. A non-zero residual count is **not** a counterexample. It marks where harder arguments, such as Shioda's P_m, Aoki's cycles or da Silva's theorem, or open questions begin. Whether the Hodge conjecture holds for all X_m^4 with gcd(m, 6) > 1 and residual > 0 (for example m = 32, 33, 36) is not settled by the results cited here. We report this as **Open** as far as our literature check goes.
* Nothing here touches the general conjecture, which is about all smooth projective varieties.

## 5. References

* S. Lefschetz, *L'analysis situs et la géométrie algébrique* (1924): the (1,1) theorem.
* P. Griffiths, "On the periods of certain rational integrals I, II", Ann. of Math. 90 (1969).
* T. Shioda and T. Katsura, "On Fermat varieties", Tôhoku Math. J. 31 (1979).
* T. Shioda, "The Hodge conjecture for Fermat varieties", Math. Ann. 245 (1979), 175–184.
* Z. Ran, "Cycles on Fermat hypersurfaces", Compositio Math. 42 (1980).
* T. Shioda, "On the Picard number of a Fermat surface", J. Fac. Sci. Univ. Tokyo Sec. IA 28 (1982), 725–734.
* N. Aoki, "On some arithmetic problems related to the Hodge cycles on the Fermat varieties", Math. Ann. 266 (1983), 23–54 (erratum 267 (1984)).
* N. Aoki and T. Shioda, "Generators of the Néron–Severi group of a Fermat surface", Progr. Math. 35 (1983), 1–12.
* N. Aoki, "Some new algebraic cycles on Fermat varieties", J. Math. Soc. Japan 39 (1987): the m = p² case.
* H. Mizukami, Picard lattice of the Fermat quartic (1975), as cited by Schütt–Shioda–van Luijk.
* M. Schütt, T. Shioda and R. van Luijk, "Lines on Fermat surfaces", J. Number Theory 130 (2010); arXiv:0812.2377.
* A. Degtyarev, "Lines generate the Picard groups of certain Fermat surfaces", arXiv:1305.3073 (2013).
* B. Heijne, "Picard numbers of complex Delsarte surfaces with only isolated ADE-singularities", arXiv:1212.5006.
* A. Beauville, "Some surfaces with maximal Picard number", arXiv:1310.3402 (2014).
* G. da Silva, "Notes on the Hodge conjecture for Fermat varieties", arXiv:2101.04739 (2021).
* "Known cases of the Hodge conjecture", survey, arXiv:2105.04695 (2021).

Figures for this part: [`docs/figures/clay_hodge/`](../figures/clay_hodge/). Numbers: [`docs/results/clay_hodge.json`](../results/clay_hodge.json).

**Update (7 December 2026).** Study H1 ([HODGE.md](HODGE.md), page /n-prime/hodge/) proved the 144(m − 5) count as a lower bound (explicit coset classes, 144 = 6!/5) and extended it to (p+1)!(m − p)/p for every prime p ≥ 5, with equality in all 108 cases tested up to m = 255.
