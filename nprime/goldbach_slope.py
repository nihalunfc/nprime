"""Goldbach study: the slope of 1 - F against ln y reduces exactly to the prime-pair sum
D(y) = (1/pi(y)) sum_{p != p' <= y} (Q(p' - p) g_p g_p' - 1), with (1 - F) ln 2n = 2 (1 - D(y)) up to O(1/pi(y)).
Usage: python -m nprime.goldbach_slope 1e8"""
import numpy as np, math, scipy.fft as sf, sys, json, time

from nprime.goldbach_theory import q_table
from nprime.sieve import primes_between
Y=int(float(sys.argv[1]))
t=time.time(); Q=q_table(2*Y+10); print('Q',time.time()-t,flush=True)
out=[]
for y in [int(Y/10**(k/4)) for k in range(16,-1,-1)]:
    p=primes_between(3,y+1).astype(float)
    g=1/(1-1/((p-1)*(p-2)))
    pi=len(p)
    L=(y-1)//2+1; arr=np.zeros(L); arr[((p-1)//2).astype(np.int64)]=g
    n=sf.next_fast_len(2*L,real=True); F=sf.rfft(arr,n); corr=sf.irfft(F*np.conj(F),n)[:L]
    PP=2*float(np.dot(Q[1:L],corr[1:L]))
    D=(PP-(pi*(pi-1)))/pi
    out.append(dict(y=y,D=D,v=2*(1-D))); print(y,D,2*(1-D),flush=True)
json.dump(out,open(f'docs/results/GB2_slope_pair_sum_{sys.argv[1]}.json','w'))
