exec(open('chak.py').read().split('import math')[0])
import mpmath as mp
from collections import Counter
mp.mp.dps=60
cnt=Counter()
for d in range(5,60000,8):
    if isqrt(d)**2==d: continue
    c=chak(d); a,b,_=c[-1]; le=mp.log(a+b*mp.sqrt(d))
    pos=[round(float(mp.log((t[0]+t[1]*mp.sqrt(d))/2)/le)*6) for t in c if abs(t[2])==4 and t[0]%2]
    if pos:
        # norm of eta at first position
        t=[t for t in c if abs(t[2])==4 and t[0]%2][0]
        cnt[(tuple(pos), t[2]//4)]+=1
print(cnt)
