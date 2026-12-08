"""BPSW (gmpy2) re-verification of the 85 record gaps (start primes as listed on Wikipedia 'Prime gap',
table rows 81-85 checked by hand there) and of the 14 window top gaps in M1_maxgaps.json; record ratios."""
import json, math, gmpy2, sys
d=json.load(open(sys.argv[1]))
prev=0; bad=0
for r in d["records"]:
    p=int(r["p"]); q=int(gmpy2.next_prime(p)); g=q-p
    ok=gmpy2.is_prime(p) and g==r["g"] and g>prev
    bad+=not ok; prev=g
print("records:",len(d["records"]),"all verified" if not bad else f"{bad} FAIL")
rs=[r for r in d["records"] if r["k"]>=5]
mx=max(rs,key=lambda r:r["g"]/math.log(int(r["p"]))**2); print("max g/ln^2 p (k>=5): %.4f at k=%d g=%d"%(mx["g"]/math.log(int(mx["p"]))**2,mx["k"],mx["g"]))
print("ratios records 75-85:",[round(r["g"]/math.log(int(r["p"]))**2,3) for r in d["records"][74:]])
print("p_85 =",d["records"][84]["p"], "(=1.014e20)")
for w in d["windows"]:
    p=int(w["top_start"]); q=int(gmpy2.next_prime(p))
    assert gmpy2.is_prime(p) and q-p==w["top"] and w["H"]<=p<w["H"]+10**10, w
print("14 window top gaps verified; total primes in JSON:",d["total_primes"],"sum:",sum(w["primes"] for w in d["windows"]))
