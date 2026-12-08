"""How large is the standard error of the GEV shape xi from 100 Gumbel block maxima?
(a) Monte Carlo: fit 300 samples of n=100 from Gumbel(500, 33) with scipy genextreme.fit (default) and with a
    location/scale-standardised fit; (b) the study's per-window bootstrap recipe (60 refits)."""
import numpy as np, warnings
from scipy.stats import genextreme, gumbel_r
warnings.filterwarnings("ignore")
rng=np.random.default_rng(7)
def fit_std(x):
    m,s=x.mean(),x.std(); c,l,sc=genextreme.fit((x-m)/s); return -c
def fit_raw(x): return -genextreme.fit(x)[0]
raw=[];std=[]
for _ in range(300):
    x=gumbel_r.rvs(500,33,size=100,random_state=rng)+rng.uniform(-1,1,100)
    raw.append(fit_raw(x)); std.append(fit_std(x))
raw=np.array(raw); std=np.array(std)
print("xi from raw fit: sd %.3f, median |xi| %.3f, frac |xi|>0.5: %.3f"%(raw.std(),np.median(abs(raw)),(abs(raw)>0.5).mean()))
print("xi from standardised fit: sd %.3f, frac |xi|>0.5: %.3f"%(std.std(),(abs(std)>0.5).mean()))
# study recipe on one sample
x=gumbel_r.rvs(500,33,size=100,random_state=rng)
c,l,s=genextreme.fit(x); bs=[genextreme.fit(genextreme.rvs(c,l,s,size=100,random_state=rng))[0] for _ in range(60)]
print("study-style bootstrap se on one Gumbel sample: %.3f (robust: IQR/1.349 = %.3f)"%(np.std(bs),(np.percentile(bs,75)-np.percentile(bs,25))/1.349))
