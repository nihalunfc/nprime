"""Independent check of the GWTC area-ratio numbers (origin-of-time v2.0, Sec. 'Tests on the densest objects').

Reads nprime/singularity_data/GWTC-4.txt with the csv module (no nprime import), selects events with
m2 >= 3 M_sun and a final mass, and computes at the catalogue MEDIANS (no Monte Carlo):
  A0 = sum_i m_i^2 (1 + sqrt(1 - chi_eff^2)),  Af = mf^2 (1 + sqrt(1 - chi_f^2))
with chi_f from two different fits: (a) the Rezzolla et al. 2008 aligned-spin formula (as in the paper),
(b) the non-spinning Buonanno-Kidder-Lehner-type fit chi_f = 2 sqrt3 nu - 3.871 nu^2 + 4.028 nu^3
(Barausse-Rezzolla / Berti et al. form) as a model-dependence check. Also reports how large chi_f
would have to be for the area to decrease, i.e. how much the check depends on the spin fit.
"""
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "..", "..", "..", "nprime", "singularity_data", "GWTC-4.txt")


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def rezzolla(q, a):
    nu = q / (1 + q) ** 2
    at = (a + a * q * q) / (1 + q * q)
    return at + at * nu * (-0.1229 * at + 0.4537 * nu - 2.8904) + nu * (2 * math.sqrt(3) - 3.5171 * nu + 2.5763 * nu * nu)


def bkl_fit(q):
    nu = q / (1 + q) ** 2
    return 2 * math.sqrt(3) * nu - 3.871 * nu ** 2 + 4.028 * nu ** 3


lines = open(PATH).read().split("\n")
head = lines[0].split()
rows = [dict(zip(head, l.split() + ["None"] * (len(head) - len(l.split())))) for l in lines[1:] if l.strip()]
out = []
for d in rows:
    m1, m2, mf, ce = (num(d[k]) for k in ("mass_1_source", "mass_2_source", "final_mass_source", "chi_eff"))
    if m1 is None or m2 is None or mf is None or m2 < 3:
        continue
    ce = ce or 0.0
    a, b = max(m1, m2), min(m1, m2)
    q = b / a
    A0 = (a * a + b * b) * (1 + math.sqrt(1 - ce * ce))
    r1 = mf * mf * (1 + math.sqrt(1 - min(rezzolla(q, ce), 0.998) ** 2)) / A0
    r2 = mf * mf * (1 + math.sqrt(1 - bkl_fit(q) ** 2)) / A0
    rmin = mf * mf / A0           # chi_f -> 1, the smallest possible final area
    out.append((d["commonName"], d["catalog.shortName"], r1, r2, rmin, (a + b - mf) / (a + b)))
print(f"events with m2 >= 3 and a final mass: {len(out)} (paper 167); catalogues: "
      f"{sorted(set(o[1] for o in out))}")
r1 = [o[2] for o in out]
r2 = [o[3] for o in out]
print(f"(a) Rezzolla fit, catalogue medians: ratio > 1 in {sum(x > 1 for x in r1)}; median {st.median(r1):.3f} "
      f"(paper 1.51); min {min(r1):.3f} at {out[r1.index(min(r1))][0]} (paper 1.13; study JSON 1.163)")
print(f"(b) non-spinning fit: ratio > 1 in {sum(x > 1 for x in r2)}; median {st.median(r2):.3f}; min {min(r2):.3f}")
print(f"if chi_f were 1 (smallest final area): ratio > 1 in {sum(o[4] > 1 for o in out)} of {len(out)}")
print(f"median radiated fraction {st.median(o[5] for o in out):.4f} (paper 4.4%)")
gw = [o for o in out if o[0] == "GW150914"][0]
print(f"GW150914: ratio {gw[2]:.3f} (paper 1.57)")
# five smallest
for o in sorted(out, key=lambda o: o[2])[:5]:
    print("  smallest:", o[0], round(o[2], 3), "radiated", round(o[5], 3))
