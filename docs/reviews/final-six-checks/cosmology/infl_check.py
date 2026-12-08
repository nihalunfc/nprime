"""Where is the horizon-entropy inflection for w0wa (BAO+CMB+SN)? Past-only vs nearest-to-today (incl. future to a=3)."""
import math, sys
import numpy as np
z = np.load(sys.argv[1], allow_pickle=False)
ORH2 = 2.4728e-5 * (1 + 7 / 8 * (4 / 11) ** (4 / 3) * 3.044)
lna = np.linspace(math.log(1 / 21), math.log(3), 6000)
a = np.exp(lna)
for combo in sys.argv[2:]:
    ch = z[f'{combo}|w0wa']
    zi_past, zi_near, za_near, npast = [], [], [], 0
    for Om, h, _, w0, wa in ch[:, :5]:
        Or = ORH2 / h**2; Ode = 1 - Om - Or
        rde = Ode * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
        E2 = Or * a**-4 + Om * a**-3 + rde
        weff = (Or * a**-4 / 3 + rde * (w0 + wa * (1 - a))) / E2
        q = 0.5 * (1 + 3 * weff)
        u = np.log(np.clip(1 + weff, 1e-300, None)) - 0.5 * np.log(E2)
        du = np.gradient(u, lna)
        def cross(y):
            s = np.where(np.diff(np.sign(y)) != 0)[0]
            xs = [lna[i] - y[i] * (lna[i + 1] - lna[i]) / (y[i + 1] - y[i]) for i in s]
            return xs
        ci, cq = cross(du), cross(q)
        past = [x for x in ci if x < 0]
        if past:
            npast += 1; zi_past.append(math.exp(-max(past)) - 1)
        if ci:
            zi_near.append(math.exp(-min(ci, key=abs)) - 1)
        if cq:
            za_near.append(math.exp(-min(cq, key=abs)) - 1)
    zi_near = np.array(zi_near)
    print(f'{combo}: inflection nearest today median z = {np.median(zi_near):.3f} (fraction in future {np.mean(zi_near < 0):.2f}); '
          f'samples with a past inflection {npast/len(ch):.2f}, their latest one median z = {np.median(zi_past):.3f}; '
          f'q=0 nearest today median z = {np.median(za_near):.3f}')
