"""Bose-Saha study: constants of the log log term, A(Y) = #{odd m : m / 2^Omega(m) <= Y}.

G(s) = prod_{p odd} (1 - (2/p)^s)^-1 = zeta(s)^(2^s) E(s), E analytic for Re s > 1/2. Selberg-Delange
with the varying exponent 2^s gives
  A(Y) = (Y / 4 C2) (log Y + 2 log 2 (log log Y + gamma) + a - 1 + O((log log Y)^2 / log Y)),
  a = 2 gamma + E'(1)/E(1).
This script checks E(1) = 1/(4 C2) and computes the predicted constant c = a - 1 + 2 log 2 gamma.
"""
import math, json
import numpy as np
from .sieve import primes_between

GAMMA = 0.5772156649015329


def constants(P=10 ** 8):
    p = primes_between(3, P).astype(float)

    def logE(s):
        t = np.sum(-np.log1p(-(2 / p) ** s) + 2 ** s * np.log1p(-p ** (-s)))
        return t + 2 ** s * math.log(1 - 2 ** (-s))
    h = 1e-5
    dlogE = (logE(1 + h) - logE(1 - h)) / (2 * h)
    C2 = float(np.prod(1 - 1 / (p - 1) ** 2))
    a = 2 * GAMMA + dlogE
    return dict(E1=math.exp(logE(1.0)), inv_4C2=1 / (4 * C2), a=a, c_pred=a - 1 + 2 * math.log(2) * GAMMA)


if __name__ == '__main__':
    print(json.dumps(constants()))
