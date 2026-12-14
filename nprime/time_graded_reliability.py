"""Study TG, check after scoring (not registered): split-half reliability of the two
irreversibility estimators. For each window, the estimator is computed on its first and second
150 s; the within-subject Spearman correlation of the halves across windows is reported.
Steady (0.5 s features) -> docs/results/TG_reliability.json; fast (raw 64 Hz) -> TG_reliability_fast.json.

    python nprime/time_graded_reliability.py {steady|fast}
"""
import sys, os, json, zlib, numpy as np, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nprime import time_graded as tg
from nprime.time_dissipation import gauss_irrev
from nprime.time_dissipation_fresh import eeg_features
from scipy.stats import spearmanr
def rel_steady(path, kind):
    name=os.path.basename(path)[:-4]
    rng=np.random.default_rng(zlib.crc32(("tg"+name).encode()))
    z=np.load(path); wins=tg.windows_pig(z) if kind=="pig" else tg.windows_hmc(z,rng)
    if len(wins)<4: return None
    F=[]
    for st,x in wins:
        x=x-np.median(x,1,keepdims=True); F.append(eeg_features(x,tg.FS)[0][:,:600])
    P=np.concatenate(F,1); mu=P.mean(1); W=np.linalg.svd(P-mu[:,None],full_matrices=False)[0][:,:5]
    a,b=[],[]
    for Fe in F:
        y=W.T@(Fe-mu[:,None])
        try: a.append(gauss_irrev([y[:,:300]],1)["cv"]); b.append(gauss_irrev([y[:,300:]],1)["cv"])
        except Exception: pass
    if len(a)<4: return None
    return spearmanr(a,b).correlation

def rel_fast(path, kind):
    name=os.path.basename(path)[:-4]
    rng=np.random.default_rng(zlib.crc32(("tg"+name).encode()))
    z=np.load(path); wins=tg.windows_pig(z) if kind=="pig" else tg.windows_hmc(z,rng)
    if len(wins)<4: return None
    F=[];RW=[]
    for st,x in wins:
        x=x-np.median(x,1,keepdims=True); F.append(eeg_features(x,tg.FS)[0][:,:600]); RW.append(x[:,::2])
    P=np.concatenate(F,1); mu=P.mean(1); W=np.linalg.svd(P-mu[:,None],full_matrices=False)[0][:,:5]
    R=np.concatenate([r-r.mean(1,keepdims=True) for r in RW],1); Wr=np.linalg.svd(R[:,::4],full_matrices=False)[0][:,:5]
    a,b=[],[]
    for Fe,rw in zip(F,RW):
        try:
            q=Wr.T@(rw-rw.mean(1,keepdims=True)); h=q.shape[1]//2
            a.append(gauss_irrev([q[:,:h]],1)["cv"]); b.append(gauss_irrev([q[:,h:]],1)["cv"])
        except Exception: pass
    if len(a)<4: return None
    return spearmanr(a,b).correlation

CACHE = os.environ.get("TG_CACHE", "/home/user/tg/cache")
if __name__ == "__main__":
    mode = sys.argv[1]
    f = rel_steady if mode == "steady" else rel_fast
    out = {}
    for kind, n in (("pig", 11), ("hmc", 40)):
        ps = sorted(p for p in os.listdir(CACHE) if p.startswith(kind))[:n]
        rs = [f(os.path.join(CACHE, p), kind) for p in ps]
        rs = [r for r in rs if r is not None and np.isfinite(r)]
        out[kind] = dict(n=len(rs), median_split_half_r=float(np.median(rs)), mean=float(np.mean(rs)),
                         positive=f"{sum(r > 0 for r in rs)}/{len(rs)}")
        print(kind, out[kind], flush=True)
    name = "TG_reliability.json" if mode == "steady" else "TG_reliability_fast.json"
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "docs", "results", name), "w"), indent=1)
