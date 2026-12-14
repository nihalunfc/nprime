# Study CM: twelve more tests on CERN open data (results)

Pre-registration: [CERN_MORE_PREREG.md](CERN_MORE_PREREG.md) (committed before any number here was computed; one amendment, also before the numbers).
Code: `nprime cern-more --figs DIR` (nprime/cern_more.py, cern_more_figs.py, ~1 min plus downloads of ~17 MB).
Results: docs/results/CM_cern_more.json. Paper draft: docs/paper/cern-more.
Companion: study CE1 (`nprime cern`) covers the multiplicity onset of flow and strangeness (the pp ridge, item 11), the time count of a collision, the CP arrow and lifetimes.

## Scorecard

| test | question | pre-registered bar | result | verdict |
|---|---|---|---|---|
| CM6a | does the entropy of the hadron count follow ln<n>? | slope in [0.9, 1.1] | 0.923 +- 0.013 (15 windows x energies) | pass |
| CM6b | is the count near maximum entropy for its mean? | S/S_geo >= 0.90 | 0.980-0.999 | pass (weak: any NBD with k ~ 1-2 does this) |
| CM6c | does the entropy inside a jet grow concavely in ln(pT R)? | ln^2 coefficient < 0 at 2 sigma | -0.051 +- 0.011 | pass |
| CM7 | does the Tsallis q-1 fall like 1/N (heat bath)? | alpha in [0.7, 1.3] (pions, pp) | -0.17 +- 0.01 (q-1 rises with N) | **fail** |
| CM8a | pp source size ~ (dN/deta)^(1/3)? | exponent in [0.25, 0.42] | 0.172 +- 0.035 | **fail** |
| CM8b | A-A lifetime ~ (dN/deta)^(1/3)? | exponent in [0.25, 0.42] | 0.284 +- 0.012 | pass |
| CM8c | fireball ticks below its entropy? | N_tau < S | 6.3 ticks vs 1.3e4 nats (ALICE) | pass (expected) |
| CM9 | muon clock under relativity | open data | none exists | **limit**; literature check 0.99982 +- 0.00090 passes |
| CM10 | onset kink = where A+A first beats p+p? | within 0.3 GeV^1/2 | kink 1.59 [1.54, 1.87], crossing 2.42 | **fail**; LHC part **limit** |
| CM11 | ridge onset in pp | - | companion study CE1 | covered there |
| CM12 | does the whole event carry >= 1 nat beyond independent parts, rising with energy? | KL >= 1 nat at all energies, rising | 0.55, 0.65, 0.74 nats (0.9, 2.36, 7 TeV) | **fail** (rises, below 1 nat) |
| CM13 | hadron spectrum: GOE, GUE or Poisson? | not GUE: r + 2 sigma < 0.603 | 0.512 +- 0.041 (36 ratios) | pass (not GUE, GOE-consistent, Poisson excluded at 3 sigma) |
| CM14 | hidden structure in event numbers / phi | Poisson gaps, flat digits, flat phi | r = 0.386 +- 0.001, p = 0.42, p = 0.021 | pass (no structure found) |
| CM15 | Benford on muon kinematics | pz, E conform; pT, M do not; Poisson energy gaps | pT, M fail as predicted; pz 0.013, E 0.028 do not conform; gaps r = 0.369 | **partly fail** (gap test spoiled by CSV rounding) |
| CM16 | is there a 0++ meson where the lattice puts the glueball? | PDG f0 within 10% of 3.55 sqrt(sigma) | f0(1500) at -2.6%; our SU(2) value -> f0(1710) at -4.0% | pass (identification not established) |
| CM17 | is the Higgs at the two-loop estimate 129 GeV? | 129 within 2 sigma | m_H = 123.7 [122.6, 124.8] GeV; 129 at 3.2 sigma | **fail** for the 129 estimate |

Pre-registered decisions: 9 pass, 6 fail or partly fail, 2 limit (CM9 open data, CM10 at the LHC), 1 covered by the companion.

## What each result says

**CM6, entropy of hadronisation.** The Shannon entropy of the charged-hadron count in CMS windows |eta| < 0.5 ... 2.4 at 0.9, 2.36 and 7 TeV tracks ln<n> with slope 0.923, and sits at 98.0-99.9% of the maximum entropy a count with that mean can have (the geometric distribution). This is what the Kharzeev-Levin picture of the proton as a maximally entangled state predicts, but it is not unique to it: any negative binomial with k between 1 and 2 is within a few percent of the bound. The efficiency falls slowly as the window widens (0.999 to 0.991 at 7 TeV). Inside jets (ALICE, 13 TeV), the bound ln<N_ch>+1 grows concavely in ln(pT R), as resummed QCD predicts (growth slows: no power law). Per-jet multiplicity distributions are not public, so only the bound is tested.

**CM7, thermalisation clock.** Fitting Tsallis-Levy spectra to ALICE pi, K, p in ten pp multiplicity classes and nine Pb-Pb centralities, q-1 does not fall like 1/N. In pp it rises with multiplicity for pions (spectra get harder), is flat for kaons, and falls weakly for protons; in Pb-Pb it falls weakly (exponents 0.06-0.28). The "finite heat bath" reading of q fails. The pion fits are poor (chi2/dof up to 15) because resonance decays fill the low-pT region; Tsallis q here tracks hard scattering and radial flow, not an approach to equilibrium. No thermalisation multiplicity can be read off.

**CM8, HBT duration.** In pp at 7 TeV (ALICE, kT ~ 0.35 GeV) the geometric-mean radius grows as (dN/deta)^0.17, half the volume law. Across central A-A collisions from 2.7 GeV to 2.76 TeV the decoupling time grows as (dN/deta)^0.284 +- 0.012, close to the 1/3 law. The fireball's thermal ticks tau_f T/hbar are about 6, against an entropy of order 10^4 nats per unit rapidity: a collision spends almost all of its entropy on things other than telling instants apart (ln N_tau / S ~ 1e-4).

**CM9, muon clock.** No CERN open dataset holds muon decay times: LHC muons have gamma c tau of kilometres and leave the detector. The CERN muon storage ring (Bailey et al. 1977) gives tau_lab/(gamma tau_0) = 0.99982 +- 0.00090 for mu+; labelled as a literature check, not new data.

**CM10, crossover onset.** The LHC has no temperature or baryon-density scan in open data (limit). At the CERN SPS (NA49 compilation), pions per wounded nucleon change slope at F = 1.59 [1.54, 1.87] GeV^1/2, but central A+A only exceeds p+p at the same F from F = 2.42. The one-nat reading ("the onset is where the whole first carries more entropy than its independent parts") fails here: the kink comes first, while A+A is still suppressed relative to p+p. Caveat: the kink fit mixes AGS and SPS points with a 5% common systematic.

**CM12, hierarchy ledger.** Treating |eta| < 0.5 windows as parts and |eta| < 2.4 as the whole, the real multiplicity distribution differs from the independent-parts prediction (NBD convolution) by KL = 0.55, 0.65 and 0.74 nats at 0.9, 2.36 and 7 TeV. The ledger rises with energy, as registered, but stays below one nat: by the project's emergence rule the whole event is not yet "emergent" over its rapidity slices at LHC Run-1 energies. A log-linear trend in sqrt(s) reaches one nat near 10^2 TeV; this is registered here as a forecast, not a result.

**CM13, hadron spectrum.** In 20 towers of established PDG hadrons with the same quantum numbers (76 levels, 36 spacing ratios), <r> = 0.512 +- 0.041: consistent with GOE (0.536), not GUE (0.603, excluded at 2.2 sigma) and not Poisson (0.386, excluded at 3.1 sigma). This matches the nuclear result of study Z1 (time-reversal-symmetric systems are GOE) and puts the hadron spectrum in a different class from the Riemann zeros. The sample is small: the `particle` PDG table omits many excited states without a PDG code.

**CM14, randomness audit.** In 100k CMS dimuon events (Run2010B), gaps between selected event numbers have <r> = 0.386 +- 0.001, the Poisson value to three decimals; last digits are flat (p = 0.42); muon phi is flat (KS p = 0.021), and no Fourier harmonic of phi stands out after the look-elsewhere effect (largest 0.0058 against a noise level of 0.0022 per harmonic, among 360). No hidden structure at this sample size.

**CM15, Benford and gaps.** pT and M do not follow Benford, as predicted (MAD 0.044, 0.029). The predicted conformity of |pz| and E fails (0.013, 0.028): trigger thresholds cut the low-momentum side and the spectra span only about two decades. The energy-gap test failed (r = 0.369) because the CSV prints six significant figures: 25,454 of 200,000 energies are exact ties. Above 100 GeV, where the rounding grid is far below the spacing, r = 0.396 +- 0.013, Poisson-consistent.

**CM16, Yang-Mills mass gap vs hadrons.** With sqrt(sigma) = 440 MeV, the SU(3) lattice 0++ glueball (3.55 sqrt(sigma) = 1.56 GeV) sits 2.6% above f0(1500); our own SU(2) value (4.08 sqrt(sigma) = 1.80 GeV) sits 4% above f0(1710). Both are long-standing glueball candidates; mixing with quark states means no identification follows. Our SU(3) pure-gauge Tc/sqrt(sigma) = 0.628 gives 276 MeV, against the QCD crossover at 156.5 MeV: light quarks lower the transition by about 43%, as known.

**CM17, Higgs mass.** 278 CMS four-lepton candidates (2011+2012), 28 in 110-150 GeV. An unbinned fit (Gaussian signal of width 1-3 GeV, the CMS four-lepton resolution, plus a linear background) gives m_H = 123.7 [122.6, 124.8] GeV with about 11 signal events; the two-loop estimate of 129 GeV is 3.2 sigma away. With the width left free (0.5-5 GeV) the fit locks onto a 0.56 GeV cluster of 5 events at 125.5 GeV; 129 GeV is then 3.3 sigma away. Either way the 129 GeV estimate fails. The published CMS Run-1 value is 125.6 +- 0.4 GeV; our crude fit is 1.7 sigma low.

## Faults and limits

- HEPData tables are published, corrected results, not raw events; every test inherits the experiments' unfolding and systematics. Systematics on P(n) are partly correlated; CM6 errors treat points as independent (conservative for the slope).
- CM7: Tsallis fits ignore resonance feed-down and flow; the test is of the "q as heat capacity" reading, not of thermalisation itself.
- CM10 relies on the wounded-nucleon model and the pion-to-entropy factor 3.6 nats per pion only for the nats column; the pass/fail decision does not use that factor.
- CM12 assumes NBD parts; the independent prediction uses the measured mean of the whole, so only shape is tested.
- CM13: 36 ratios is a small sample; towers are built from the `particle` package's PDG table (version in the results file).
- CM17: the width bound was chosen after the unconstrained fit misbehaved; both fits are reported and both reject 129 GeV.
- Raw AOD event files are not used here (the companion study reads ALICE AO2D). eospublic.cern.ch fails TLS through the sandbox proxy; the same files download from opendata.cern.ch/eos/opendata/.

## Data provenance

HEPData records ins879315 (CMS), ins2725603, ins1784041, ins1222333, ins884741, ins881884 (ALICE), ins586383 (NA49); CERN Open Data records 700 (CMS Run2010B dimuon CSV) and 5200 (CMS H->4l candidates 2011-2012); PDG masses via the `particle` package.
