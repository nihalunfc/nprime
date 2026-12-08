# Paper: Einstein's constant, Boltzmann's entropy and the cosmic horizon

Build: `pdflatex main.tex` twice. Figures and tables: `nprime cosmo --out cosmo/` then `nprime cosmo-paper --chains cosmo/chains.npz`.
Categories: astro-ph.CO (primary), cross-list gr-qc. Author: Nihal Vellaramkallingal Sulaiman, Independent Researcher.

**v2.0 (8 Dec 2026):** now also contains Section "Is cosmic history an entropy optimisation?" (formerly `../entropy-optimisation/` v0.1): `nprime cosmo-opt --chains cosmo/chains.npz --out cosmo_opt/` then `nprime cosmo-opt-paper --results cosmo_opt/` writes fig1_q, fig2_entropy, fig3_cep_fr to `../entropy-optimisation/figs/`; copy them here as `figs/fig4_q.pdf`, `figs/fig5_entropy.pdf`, `figs/fig6_cep_fr.pdf`.

**v2.1 (8 Dec 2026):** independent two-pass review ([docs/reviews/2026-12-08-final-six.md](../../reviews/2026-12-08-final-six.md), detail in `docs/reviews/final-six/cosmology.md`, scripts in `docs/reviews/final-six-checks/cosmology/`). Subtitle now "cosmic composition as a Fisher–Rao gradient flow" (the flow ascends 1−2q, not an entropy); abstract numbering fixed; replicator results credited as textbook (Shahshahani, Hofbauer–Sigmund, Harper) with the cosmological reading as the contribution; entropy ledger before stars uses Egan & Lineweaver's observable-universe entries (1.1×10^90, S/S_max 10^−34.3, was 4.0×10^88 and 10^−35.7 from mixing their two tables); w0wa entropy inflection z≈0.2; ln S at +100 Gyr for w = 0 is 4.88; label of "Greedy versus bounded" and the status of (P1)–(P4) corrected; Verification paragraph replaced.
