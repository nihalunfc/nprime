import mpmath as mp, numpy as np, sys
from multiprocessing import Pool
mp.mp.dps=20
def f(n): return float(mp.zetazero(n).imag)
if __name__=="__main__":
    K=int(sys.argv[1])
    with Pool(4) as p: z=p.map(f, range(1,K+1), chunksize=50)
    np.save(sys.argv[2], np.array(z)); print("done", z[-1])
