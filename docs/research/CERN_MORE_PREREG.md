# Study CM: twelve more tests on CERN open data (pre-registration)

Registered 2026-12-14 before any of the result numbers below were computed.
Only table headers and file listings had been read when this file was written.
Every test is reported whatever the outcome. A test that the public data
cannot support is marked **limit** with the reason.

Companion study: CE1 (`nprime cern`, page /n-prime/cern-collisions/) owns the
multiplicity onset of flow and strangeness (including the pp ridge), the time
count of a collision, the CP arrow, lifetimes as clocks and the number-pattern
control. Item 11 below is therefore answered there and only cited here.

## Data (all public, fetched at run time, never committed)

| key | source | used for |
|---|---|---|
| CMS-MULT | HEPData ins879315, CMS charged multiplicity P(n), \|eta\|<0.5..2.4, 0.9/2.36/7 TeV | CM6, CM12 |
| ALICE-JET | HEPData ins2725603, ALICE <N_ch> in leading charged jets vs pT, R | CM6 (jets) |
| ALICE-PID13 | HEPData ins1784041, ALICE pi/K/p pT spectra in 10 multiplicity classes, pp 13 TeV | CM7 |
| ALICE-PbPb | HEPData ins1222333, ALICE pi/K/p pT spectra, Pb-Pb 2.76 TeV, centrality | CM7 |
| HBT | HEPData ins884741 (ALICE pp 7 TeV 3D radii), ins881884 (ALICE Pb-Pb radii, decoupling time compilation), ins1714695 (ALICE pp 7 TeV radii vs multiplicity) | CM8 |
| NA49 | HEPData ins586383, pion multiplicity per wounded nucleon vs Fermi variable F, A+A and p+p (CERN SPS) | CM10 |
| PDG | `particle` Python package (PDG mass table) | CM13, CM16 |
| CMS-DIMU | CERN Open Data record 700, 100k dimuon events, Run2010B | CM14, CM15 |
| CMS-H4L | CERN Open Data record 5200, H->4l candidate events 2011+2012 | CM15, CM17 |

## Tests and pass bars

**CM6 Entropy of hadronisation (Kharzeev-Levin entanglement picture).**
(a) Shannon entropy S of P(n) per window and energy vs ln<n>. Pass if the
slope dS/dln<n> over the 15 window x energy points lies in [0.9, 1.1].
(b) Max-entropy efficiency S/S_geo with S_geo the geometric (max-entropy at fixed
mean) value. Pass if S/S_geo >= 0.90 in every window. (c) Inside jets: the
entropy bound ln<N_ch>+1 vs ln(pT R) is concave (MLLA-like, coefficient of
ln^2 < 0 at 2 sigma). Per-jet multiplicity distributions are not public, so
only the bound is tested.

**CM7 Thermalisation clock.** Tsallis (Levy) fits to pi, K, p pT spectra in
each multiplicity class (pp 13 TeV) and centrality class (Pb-Pb 2.76 TeV).
Prediction (finite heat bath, q-1 = 1/C_V): q-1 ~ (dN/deta)^-alpha with
alpha in [0.7, 1.3] for pions. The "thermalisation multiplicity" N_th is where
the fit reaches q-1 = 0.05.

**CM8 HBT duration vs entropy.** (a) One law R_inv ~ (dN/deta)^(1/3) for pp:
fitted exponent in [0.25, 0.42]. (b) Central A-A decoupling time
tau_f ~ (dN/deta)^(1/3) across energies: exponent in [0.25, 0.42].
(c) The time count N_tau = tau_f T_fo / hbar (thermal ticks of the fireball)
is far below the entropy S ~ 7.5 dN/deta in every system (the ceiling
ln N_T <= S cannot be saturated). Pass if N_tau < S everywhere.

**CM9 Muon clock under relativity.** No CERN open dataset contains muon decay
times (LHC muons have gamma c tau of kilometres). **limit** for open data.
Literature check only (labelled as such): CERN muon storage ring (Bailey et al.
1977): pass if |tau_lab/(gamma tau_0) - 1| < 2e-3.

**CM10 Crossover onset.** The LHC has no temperature scan in open data
(**limit** for LHC). CERN SPS energy scan (NA49): one-nat reading of the
emergence rule says the onset is where A+A first carries more entropy than the
same number of independent p+p collisions (shuffled parts). Pass if the kink
F_k in <pi>/<N_W> vs F (two-line fit) and the crossing F_x where A+A exceeds
p+p agree within 0.3 GeV^1/2.

**CM11 Ridge onset in pp.** Answered by companion study CE1.

**CM12 Hierarchy ledger.** Parts = |eta|<0.5 windows; whole = |eta|<2.4.
Independent-parts prediction from NBD convolution (k scales with the mean).
Correlation ledger I = S_indep - S_obs in nats. Pass if I >= 1 nat at all
three energies and I rises with sqrt(s).

**CM13 Hadron spectrum statistics.** Established PDG hadrons grouped by
(baryon number, strangeness, charm, beauty, isospin, J, P); sequences with >= 3
levels; ratio statistic <r> of consecutive spacings (no unfolding needed).
Reference: Poisson 0.386, GOE 0.536, GUE 0.603. Pass for "not GUE" if
<r> + 2 sigma < 0.603. GOE consistent if |<r> - 0.536| < 2 sigma.

**CM14 Randomness audit.** CMS-DIMU: (a) gaps between consecutive selected
event numbers within a run: ratio statistic <r> consistent with Poisson
(0.386) within 3 sigma; (b) last digit of event number uniform (chi2 p > 0.01);
(c) muon phi uniform (KS p > 0.01). Detector structure in phi is expected
and will be reported if found.

**CM15 Benford and gaps.** First-digit test (MAD, Nigrini bands) on |px|,
|py|, |pz|, E, pT, M of CMS-DIMU muons. Prediction: |pz| and E conform
(MAD < 0.012); pT and M do not (MAD > 0.015). Sorted-energy spacings: <r>
Poisson within 3 sigma.

**CM16 Yang-Mills mass gap vs hadrons.** With sqrt(sigma) = 440 MeV, our
SU(2) lattice 0++ (m/sqrt(sigma) = 4.08) and the SU(3) literature value 3.55
give glueball masses; pass if a PDG isoscalar 0++ state lies within 10% of
the SU(3) value. Our SU(3) Tc/sqrt(sigma) = 0.628 vs the QCD crossover 156.5 MeV
is reported (pure gauge vs full QCD, expected to differ).

**CM17 Higgs mass vs the two-loop estimate 129 GeV.** Unbinned fit of m4l in
[110, 150] GeV, Gaussian signal + linear ZZ background, 2011+2012. The 129 GeV
estimate fails if it lies more than 2 sigma from the fitted mass.

## Amendment 1 (2026-12-14, before any CM12 number was computed)

CM12 as first written used I = S_indep - S_obs. That sign is ill-defined:
independent parts give a *narrower* sum, so correlated parts raise S_obs and
I would come out negative whatever the correlations. The ledger is replaced by
D = KL(P_obs || P_indep), the nats needed to tell the real whole from the
shuffled (independent) parts, which is >= 0 by construction, plus the signed
entropy excess S_obs - S_indep reported alongside. Pass bar unchanged in
spirit: D >= 1 nat at all three energies and D rising with sqrt(s).

CM9 literature numbers (Bailey et al., Nature 268, 301, 1977): gamma = 29.327,
tau(mu+) = 64.419(58) us, tau(mu-) = 64.368(29) us; tau_0(mu+) from PDG
2.1969811(22) us. The mu- check needs the mu- proper lifetime, which the
paper itself derives assuming relativity, so only mu+ is a test.
