"""Scan one 1e8 block [lo, lo+1e8) by successive gmpy2.next_prime (BPSW): #primes, largest gap starting in it.
Usage: bpsw_block_scan.py lo"""
import sys, gmpy2, time
lo=int(sys.argv[1]); hi=lo+10**8; t=time.time()
p=int(gmpy2.next_prime(lo-1)); n=0; best=0; where=None
while p<hi:
    q=int(gmpy2.next_prime(p)); n+=1
    if q-p>best: best=q-p; where=p
    p=q
print(lo, n, best, where, "%.0fs"%(time.time()-t))
