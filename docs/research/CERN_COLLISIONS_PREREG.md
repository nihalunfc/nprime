# Study CE1 — pre-registration: emergence, time and entropy in CERN collision data

Registered 2026-12-14 (UTC time = this file's first commit), before any onset statistic, time
count, entropy fit, CP asymmetry, lifetime fit or multiplicity-pattern test was computed.
What had been looked at before registration (data-quality only): the K0S and Lambda invariant-mass
peaks and ten event multiplicities from one ALICE AO2D file (run 244975), to check the reader.
Author: Nihal Vellaramkallingal Sulaiman (Independent Researcher).

## Data (all public; nothing large is committed)

* **ALICE Pb-Pb, sqrt(s_NN) = 5.02 TeV, LHC15o, AO2D** (CERN Open Data records 11400-11484,
  doi:10.7483/OPENDATA.ALICE.*), streamed from `https://opendata.cern.ch/eos/opendata/alice/2015/LHC15o/...`,
  summarised per event by `nprime/cern_aod.py` and deleted. Files are drawn round-robin from 16
  randomly chosen runs (seed 1/7). Event selection: valid V0M centrality 0-90 %, |z_vtx| < 10 cm,
  at least one selected track, and a pile-up cut (selected tracks vs SPD tracklets within the
  central 99.5 % band of that relation, fixed before looking at any physics output).
  Tracks: TPC+ITS refit, >= 70 crossed rows, chi2/cluster < 4, SPD hit, pT-dependent DCA_xy,
  |DCA_z| < 2 cm, |eta| < 0.8, 0.2 < pT < 5 GeV/c.
* **LHCb B -> h h h** (CERN Open Data record 4900, 2011 data, MagnetUp + MagnetDown).
* **HEPData**: ALICE ins1471838 (strange/pi ratios vs dN/deta, pp 7 TeV, p-Pb, Pb-Pb),
  ins1723697 (v2{2}, v2{4} vs Nch in pp, p-Pb, Xe-Xe, Pb-Pb), ins1384807 (pion HBT radii vs
  centrality, Pb-Pb 2.76 TeV), ins1410589 (dNch/deta vs centrality, Pb-Pb 5.02 TeV), ins2070408,
  plus further dN/deta-vs-energy tables named in the code.
* **PDG** masses, widths and lifetimes through the `particle` Python package (PDG 2024 table).
* Published T-violation numbers: CPLEAR A_T (Phys. Lett. B 444 (1998) 43), BaBar Delta S_T^{+-}
  (PRL 109 (2012) 211801).

## Test E — does collective behaviour switch on at one nat?

Definition (study G1): collective information C = KL(P || P_perp), P_perp the product of the
parts' marginals. In collisions the shuffle null is **event mixing**: tracks drawn from different
events of the same multiplicity and vertex class. C is certified from below by the
Donsker-Varadhan bound C >= E_P[T] - ln E_mix[e^T] with the flow critic
T = sum_{n=2,3} ln < prod_i (1 + 2 v_n cos n(phi_i - Psi)) >_Psi, the v_n taken from the
other half of the events (cross-fitting). Emergent = C >= 1 nat.

Theory fixed before data: for N particles with flow v_n and a random plane,
C_n = E ln I0(2 v_n |Q_n|) - N v_n^2, a function of chi_n^2 = N v_n^2 only. C_n = 1 nat at
**chi^2* = 2.05** (C = 0.32 at chi^2 = 1; 3.285 nats, the arrow threshold, at chi^2 = 4.80).

* **E1** (where): the measured multiplicity N*_DV at which the certified C crosses 1 nat satisfies
  chi^2(N*) = N* (v2{2}^2 + v3{2}^2 weighted as above) in [1.5, 2.8]. FAIL outside.
* **E2** (same as conventional collectivity?): N*_DV within a factor 2 of the multiplicity where
  c2{4} first becomes negative in the same events. FAIL otherwise.
* **E3** (small systems, prediction): using HEPData v2{2} and Nch, **no pp class and no p-Pb class
  reaches chi^2 >= 2.05** inside the ALICE barrel acceptance (per-event collective information
  below one nat, although the ensemble is collective). FAIL if any class does.
* **E4** (strangeness): per-event composition information D(N) = M(N) KL(p(N) || p_0), with p the
  pi/K/Lambda/Xi/Omega fractions from HEPData (ins1471838) and p_0 the lowest-multiplicity pp
  class (independent-source null), crosses 1 nat at dN/deta = N*_s. PASS if N*_s is within a
  factor 3 of the flow onset (in dN/deta, converted with the ALICE acceptance factor). The own
  K0S and Lambda per-track yields vs centrality in the AO2D are a shape cross-check only
  (uncorrected for efficiency).
* **E5** (sharpness): the onset is smooth. PASS if C(N) is described by the chi^2 law above
  (no step larger than 3 sigma between adjacent multiplicity classes beyond the law).

## Test 1 — how many instants does a collision last?

N_Pl = integral of k_B T(tau)/hbar dtau from tau_0 = 0.6 fm/c to tau_f (Planckian ticks, the
fastest thermal relaxation), Bjorken cooling T = T_0 (tau_0/tau)^(1/3) with entropy fixed by
dS/deta = 7.5 dNch/deta, tau_f from R_long(m_T) = tau_f sqrt(T_kin/m_T) fits (T_kin = 0.12 GeV)
to the ALICE HBT radii per centrality. Also the Margolus-Levitin count 2 E tau_f/(pi hbar).
* **H1**: fit N_Pl ~ S^beta across centralities. Records law if beta in [0.85, 1.15]; counter law
  if beta in [0.40, 0.60]; otherwise "neither". Expectation written now: tau_f ~ (dN/deta)^(1/3)
  gives beta near 1/3, i.e. "neither" (the fireball is a clock that wastes most of its entropy).

## Test 2 — entropy per collision vs energy

* **H2a**: (2/<N_part>) dNch/deta in central A-A follows s^alpha with alpha in [0.13, 0.18].
* **H2b**: the own ALICE tracklet dN/deta ratio (0-5 %)/(70-80 %) matches the published ratio
  within 10 %.
* **H2c**: entropy per Planckian instant S/N_Pl reported vs energy (no bar; descriptive).

## Test 3 — arrow of time from CP violation, in nats

Arrow information per event = KL(P_forward || P_reversed) of the observed distribution.
* Kaons: from CPLEAR A_T, per event A ln((1+A)/(1-A)) ~ 2 A^2. **H3a**: below 1e-3 nats per event;
  events needed for 3.285 nats reported.
* B mesons: from BaBar Delta S_T and the B0 rate law (x_d = 0.77), per flavour-tagged pair.
  **H3b**: between 0.01 and 1 nat per perfectly tagged pair.
* LHCb B+- -> K+- K+ K- (own analysis of record 4900): global A_CP reproduces the published LHCb
  value (-0.036 +- 0.008) within 2 sigma (**H3c**), and the matter-antimatter information per
  decay (global and best Dalitz region) is reported. CP asymmetry is a T asymmetry only through
  CPT; it is labelled as such.

## Test 4 — unstable particles as clocks

* Fixed now: an exponentially decaying particle read as "decayed or not" gives at most
  I = 0.1795 nats, **N_T = 1.197**, at an observation window of 5.49 lifetimes, for every species.
  **H4a**: K0S and Lambda decay-length distributions in the AO2D give c tau within 10 % of PDG
  (2.684 cm, 7.89 cm) in a 2-30 cm window, and their empirical N_T equals 1.197 within 3 %.
* **H4b** (ensemble counter): N independent decaying particles read by their survivor count give
  ln N_T = beta ln N + c with beta in [0.45, 0.55] (counter law, L1).
* **H4c**: Compton ticks per lifetime m/Gamma span many decades across the PDG table but the
  readable count stays 1.197 (ticks are not instants). Reported: fraction of hadrons with
  m/Gamma < 2.

## Test 5 — number patterns in multiplicities (control)

On the per-event selected-track and tracklet multiplicities: (a) excess of prime multiplicities
over a local quadratic interpolation of neighbours, (b) uniformity of residues mod m, m = 2..12,
(c) parity. Significance alpha = 0.01 after Bonferroni over all tests. **Prediction: null for
every number-theoretic test**; a parity effect, if any, is attributed to charge conservation and
checked against opposite-sign pair counts.

## Reporting

Every bar above is reported PASS / FAIL / NOT TESTED with the numbers, including failures and
anything that could not be done (with the reason), on the study page and in the paper.
