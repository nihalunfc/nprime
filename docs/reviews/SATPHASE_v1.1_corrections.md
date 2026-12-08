# SATPHASE (study C1) — v1.1 corrections

Internal re-verification (7 Dec 2026) re-ran the measurements on finer grids and found four
errors in v1.0, all now corrected in `docs/research/SATPHASE.md`, the figures, the page and the
paper. v1.0 is kept; v1.1 supersedes it.

1. **3-XORSAT window — was wrong.** v1.0 reported "no power law (1/ν ≈ 0.08)". That was an
   artifact of an α-grid (step 0.02–0.06) coarser than the window, so W(N) saturated at the grid
   step. On a fine grid (step 0.005, N = 250–4000, GF(2) rank) the window is a clean power law,
   1/ν = 0.61 (r² = 0.999), consistent with the proven Θ(N^(−1/2)) window of random k-XORSAT
   (cf. arXiv:1610.07431). A discontinuous (1RSB) transition still has a power-law window.
2. **2-SAT grid.** Same saturation at coarse grids (W(32000) ≈ W(128000)). Fine grid (step 0.01,
   N = 2000–128000) gives 1/ν = 0.30 (r² = 0.92). Conclusion (≈ N^(−1/3)) unchanged; dropped the
   phrase "from first principles".
3. **"Sharpness independent of complexity class" — removed.** The finite-size exponents differ by
   family (ν = 3 for 2-SAT, 2 for 3-XORSAT, ≥ 2 for 3-SAT by Wilson 2002). Restricted to a visual
   remark about fixed-size curves.
4. **3-XORSAT local-search stall.** The stall sets in below α_d ≈ 0.818 (fails at α = 0.7), so it
   is the local-search / whitening transition of Semerjian–Monasson (2003), not the overlap-gap /
   clustering barrier at α_d. Attribution corrected.
5. **Factoring baseline / coNP witness.** Trial division costs π(√N) (local exponent ≈ 0.45 over
   16–40 bits), stated precisely; CDCL's 0.46 matches it. The coNP witness is the full prime
   factorization with a Pratt certificate of primality for each factor, not "a Pratt certificate".
6. **N ≤ 18 enumeration.** Labelled as finite-size proxies for the asymptotic backbone/clustering/
   complexity transitions, read as trends, not exact asymptotic onsets.

Credit: raised by the project's paper re-verification pass; reproduced independently here before
adopting.
