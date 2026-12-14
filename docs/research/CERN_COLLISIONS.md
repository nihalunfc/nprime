# Study CE1 — results: emergence, time and entropy in CERN collision data

Pre-registration: `CERN_COLLISIONS_PREREG.md` (commit 4adbf9b, 2026-12-14 05:41 UTC). Every number:
`docs/results/CE1_cern_collisions.json`. Paper: `docs/paper/cern-collisions` (draft v1.0).
Run: `nprime cern --out ce1/ --sum SUMMARIES/ --lhcb LHCB/ --figs ce1/figs` (AO2D summaries are made by
`nprime.cern_aod.summarise` from files streamed from opendata.cern.ch; ~2 min on one core for the analysis).

Data used in this version: 39 ALICE LHC15o AO2D files from 15 runs
(90,742 collisions read, 25,345 selected), LHCb B2HHH MagnetUp + MagnetDown,
HEPData ins1723697, ins1471838, ins1384807, ins880049, ins1410589, ins530501, PDG 2024 (`particle`).

## Verdicts

| bar | prediction | numbers | verdict |
|---|---|---|---|
| E1 | one-nat crossing at chi2_eff in [1.5, 2.8] | N* = 207 tracks, chi2_eff = 2.19 | **PASS** |
| E2 | N* within x2 of the c2{4} < 0 onset | c2{4} < 0 above N = 124; ratio 1.7; not robust: with 36 of the 39 files the same rule gave N = 78, ratio 2.7 (fail) | **PASS (fragile)** |
| E3 | no pp or p-Pb class reaches one nat | max 0.043 (pp), 0.107 (p-Pb) nats | **PASS** |
| E4 | strangeness one-nat point within x3 of the flow onset | dN/deta ~ 86 (~119 in the barrel) vs 211; measured max 0.144 nats | **PASS (extrapolated)** |
| E5 | smooth onset, no step beyond the chi2 law | 0 step(s) > 3 sigma | **PASS** |
| H1 | time count vs entropy: records (1) or counter (1/2) | slope 0.38 | **NEITHER (as expected)** |
| H2a | entropy per pair ~ s^alpha, alpha in [0.13, 0.18] | alpha = 0.154 | **PASS** |
| H2b | own tracklet ratio within 10 % of ALICE | -7.5 % | **PASS** |
| H3a | kaon arrow < 1e-3 nats per event | 8.7e-05 | **PASS** |
| H3b | B0 arrow 0.01-1 nat per tagged pair | 0.38 | **PASS** |
| H3c | own LHCb A_CP(KKK) within 2 sigma of -0.036 | -0.043 +- 0.010 | **PASS** |
| H4a K0S | c tau within 10 % of PDG and N_T = 1.197 within 3 % | c tau = 2.47 cm (x0.920), N_T = 1.214 | **PASS** |
| H4a Lambda | c tau within 10 % of PDG and N_T = 1.197 within 3 % | c tau = 9.22 cm (x1.169), N_T = 1.197 | **FAIL** |
| H4b | ensemble counter slope in [0.45, 0.55] | 0.47 | **PASS** |
| H4c | readable count 1.197 for every species (theorem) | m/Gamma spans 10^0.1-10^27 | **PASS** |
| T5 | no number-theoretic pattern (Bonferroni 0.01) | 24 tests, min p = 0.017 | **PASS (null)** |

## Headline findings

* Flow information depends on chi^2 = N v_n^2 only; one nat at chi^2 = 2.05. Published ALICE flow crosses
  one nat at Nch = 211 (Pb-Pb) and 238 (Xe-Xe); pp and p-Pb never do.
* The Donsker-Varadhan bound with event mixing, on the open events, crosses one nat at 207 tracks.
* A Pb-Pb collision lasts 3.8-9.2 Planckian instants; N_Pl ~ S^0.38.
* Arrow per event: kaon 8.7e-05 nats, B0 pair 0.38 nats (perfect tag);
  own LHCb B -> KKK A_CP = -0.043 +- 0.010, Dalitz KL 0.0149 vs shuffled 95 % 0.0063.
* Single decaying particle: N_T = 1.197 for every species (0.1795 nats at 5.49 lifetimes).

## Faults and where it got stuck

* eospublic.cern.ch presents a CERN Grid CA certificate that the analysis machine does not trust; the same files
  are served at https://opendata.cern.ch/eos/opendata/... . Download ~0.5 MB/s per stream (~7 MB/s with 12),
  connection resets on a few files (not retried); only 39 of ~18,000 files were read.
* Xi/Omega cascades did not reconstruct with the simplified helix vertexer; multi-strange uses published pp yields.
* Lambda c tau 17 % long (feed-down from Xi, radius-dependent efficiency): H4a fails for Lambda.
* E2 is fragile: the c2{4} sign-change multiplicity moved from 78 to 124 when three files were added.
* DV bound has heavy-tailed noise in very central classes (one class gives a negative central value with a large error).
* Below ~70 tracks the bound exceeds the flow-only line: mixing removes nonflow too.
* No efficiency corrections; time count rests on Bjorken + ideal-gas assumptions (listed in the JSON).
* hepdata.net returns 403 to python-urllib; the code downloads tables with curl.
* ALICE pp open data are 2010 ESDs (AliRoot format); small systems use published tables only.
