import itertools, json, math, sys, time, os
os.environ["OMP_NUM_THREADS"] = "1"
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nprime.cp_cert import certified
TS = [0.5, 1, 2, 5, 10, 20, 50]
MS = [64, 256, 1024, 4096]

def uni2(r, cur):
    a1, b1, a2, b2 = r
    cA, cB = cur
    return [(0,1,a1,cA),(1,0,b1,-cA),(0,1,a2,cB),(1,0,b2,-cB)]

def tri(r, cur):
    pairs = [(0,1),(1,2),(2,0)]
    E = []
    for k, (i, j) in enumerate(pairs):
        c = cur[k]
        E += [(i, j, r[2*k], c), (j, i, r[2*k+1], -c)]
    return E

def ring4(r, cur):
    E = []
    for k in range(4):
        i, j = k, (k+1) % 4
        c = cur[k]
        E += [(i, j, r[2*k], c), (j, i, r[2*k+1], -c)]
    return E

def job(args):
    fam, r, cur, T = args
    E = {"uni2": uni2, "tri": tri, "ring4": ring4}[fam](r, cur)
    t0 = time.time()
    for M in MS:
        res = certified(None, None, T, M, edges=E)
        if res["Nup"] <= res["ceiling"]: break
    return dict(fam=fam, rates=r, cur=cur, T=T, M=res["M"], Nup=res["Nup"], Ngrid=res["Ngrid"],
                Sigma=res["Sigma"], ceiling=res["ceiling"], certified=bool(res["Nup"] <= res["ceiling"]),
                margin_cert=res["ceiling"]-res["Nup"], secs=time.time()-t0)

def cases(fam, quick=False):
    if fam == "uni2":
        G = [0.1, 0.3, 1, 3, 10]
        for r in itertools.product(G, repeat=4):
            for cur in [(1, 0), (1, -1)]:
                for T in TS: yield (fam, r, cur, T)
    if fam == "tri":
        G = [0.1, 1, 10]
        for r in itertools.product(G, repeat=6):
            for cur in [(1, 0, 0), (1, 1, 1)]:
                for T in TS: yield (fam, r, cur, T)
    if fam == "ring4":
        G = [0.1, 1, 10]
        for r in itertools.product(G, repeat=8):
            for T in [1, 10, 50]: yield (fam, r, (1, 1, 1, 1), T)

if __name__ == "__main__":
    fam = sys.argv[1]; out = sys.argv[2]
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    C = list(cases(fam))
    if lim: 
        import random; random.seed(1); C = random.sample(C, lim)
    t0 = time.time(); res = []
    with Pool(4) as p:
        for i, r in enumerate(p.imap_unordered(job, C, chunksize=4)):
            res.append(r)
            if (i+1) % 500 == 0: print(i+1, len(C), round(time.time()-t0), flush=True)
    json.dump(res, open(out, "w"))
    bad = [r for r in res if not r["certified"]]
    print(fam, len(res), "certified", len(res)-len(bad), "not", len(bad), "time", round(time.time()-t0))
    for r in sorted(bad, key=lambda r: r["margin_cert"])[:10]: print(r)
