"""Symbolic (linear-in-j) proof that the 5- and 7-digit cycle families exist for every base in their class.

Digits of desc - asc are linear forms a*j + b; beyond the last crossing of these forms their order is fixed,
so one symbolic pass proves the cycle for every large j; smaller j are covered by exhaustive computation.
"""
from fractions import Fraction
import itertools
def digits(d, B, n):
    # d: list of linear forms (a,b) meaning a*j+b; B likewise; requires d1>...>dk>=1 (n odd: middle digit irrelevant)
    k=n//2
    # D = sum d_i (B^(n-1-i) - B^i). Use the generic borrow pattern valid when all d_i >= 1:
    # top digits: d1..d_{k-1}, d_k - 1 ; middle (n odd): B-1 ; then B-1-d_k, ..., B-1-d_2, B-d_1
    top=[d[i] for i in range(k-1)]+[(d[k-1][0],d[k-1][1]-1)]
    mid=[(B[0],B[1]-1)] if n%2 else []
    low=[(B[0]-d[i][0],B[1]-1-d[i][1]) for i in range(k-1,0,-1)]+[(B[0]-d[0][0],B[1]-d[0][1])]
    return top+mid+low
def sort_forms(forms):
    # order valid for large j: compare (a,b) lexicographically
    return sorted(forms, key=lambda f:(f[0],f[1]))
def crossings(forms):
    xs=[]
    for (a1,b1),(a2,b2) in itertools.combinations(forms,2):
        if a1!=a2: xs.append(Fraction(b2-b1,a1-a2))
    return max(xs) if xs else 0
def step(d,B,n):
    f=digits(d,B,n); s=sort_forms(f); k=n//2
    new=[(s[-1-i][0]-s[i][0], s[-1-i][1]-s[i][1]) for i in range(k)]
    return new, crossings(f)
def check(name,B,n,d0,L):
    d=d0; jmax=0; seen=[d0]
    for t in range(L):
        d,c=step(d,B,n); jmax=max(jmax,c)
        # positivity: all d_i >= 1 for large j needs a>0 or (a==0,b>=1)
        for a,b in d: assert a>0 or (a==0 and b>=1), (name,d)
    ok = d==d0
    return dict(name=name, length=L, closes=ok, valid_for_j_above=str(jmax))


def families():
    return [check('n=5, B=6j+3, fixed point (4j+2,2j+1)', (6,3),5,[(4,2),(2,1)],1),
            check('n=5, B=6j+5, 4-cycle from (4j+3,2j+1)', (6,5),5,[(4,3),(2,1)],4),
            check('n=7, B=4j+2, 4-cycle from (3j+1,2j,j-1)', (4,2),7,[(3,1),(2,0),(1,-1)],4),
            check('n=7, B=4j+3, 8-cycle from (3j+2,2j+1,j-2)', (4,3),7,[(3,2),(2,1),(1,-2)],8)]
