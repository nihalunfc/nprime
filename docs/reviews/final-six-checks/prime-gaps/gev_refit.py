"""Refit GEV/Gumbel to block maxima of the windows recomputed here (2e12 also by the independent C sieve, identical),
Gumbel fit; compare Gumbel beta, mu (xi: see gev_profile.py; a scipy fit on standardised data was
found unreliable, so xi is not refitted here) with M1_maxgaps.json. Usage: gev_refit.py JSON npz..."""
import sys, json, numpy as np, warnings
from scipy.stats import genextreme, gumbel_r
warnings.filterwarnings("ignore")
d=json.load(open(sys.argv[1])); ref={g["H"]:g for g in d["gev"]}
rng=np.random.default_rng(2)
for f in sys.argv[2:]:
    z=np.load(f); H=int(z["H"]); x=z["gmax"]+rng.uniform(-1,1,z["gmax"].size)
    mu,beta=gumbel_r.fit(x)
    print(f"H={H:.0e}: Gumbel beta={beta:.2f} (JSON {ref[H]['beta']:.2f}), mu={mu:.1f} (JSON {ref[H]['mu']:.1f}); primes={z['count'].sum()} top={z['gmax'].max()}")
