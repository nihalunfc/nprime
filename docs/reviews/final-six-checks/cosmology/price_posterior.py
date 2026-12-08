"""Independent Price-equation test on the C1 posterior chains (w0wa CPL), all samples.

q'(today) = -(9/2) Var_Omega(w) + (3/2) Omega_de w_de',  w_de' = dw/dlna = -w_a at a = 1.
Chains: columns (Omega_m, h, omega_b, w0, wa[, M_B]). Radiation as in the paper's model section.
Also: z of the minimum of q(z) on 0 <= z <= 3, and the redshifts of q = 0 and of the horizon-entropy inflection.
"""
import math, sys
import numpy as np

z = np.load(sys.argv[1], allow_pickle=False)
ORH2 = 2.4728e-5 * (1 + 7 / 8 * (4 / 11) ** (4 / 3) * 3.044)
zg = np.linspace(0, 3, 3001)
a = 1 / (1 + zg)


def hist(Om, h, w0, wa):
    Or = ORH2 / h**2
    Ode = 1 - Om - Or
    rde = Ode * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
    E2 = Or * a**-4 + Om * a**-3 + rde
    w = w0 + wa * (1 - a)
    weff = (Or * a**-4 / 3 + rde * w) / E2
    return 0.5 * (1 + 3 * weff), weff, np.sqrt(E2)


def first_cross(x, y):
    s = np.where(np.diff(np.sign(y)) != 0)[0]
    if not len(s):
        return np.nan
    i = s[0]
    return x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])


print(f"{'data':18s} {'n':>5s} {'P(q\'>0)':>8s} {'q0 med [16,84]':>24s} {'sel':>7s} {'drift':>7s} {'z_qmin':>7s} {'z_acc':>6s} {'z_infl':>6s}")
for combo in ('BAO+CMB', 'BAO+BBN', 'BAO+CMB+SN', 'BAO+CMB+SN+SH0ES', 'BAO+BBN+SN', 'CMB+SN', 'SN+SH0ES'):
    ch = z[f'{combo}|w0wa']
    Om, h, w0, wa = ch[:, 0], ch[:, 1], ch[:, 3], ch[:, 4]
    Or = ORH2 / h**2
    Ode = 1 - Om - Or
    weff = Or / 3 + Ode * w0
    var = Or * (1 / 3 - weff) ** 2 + Om * weff**2 + Ode * (w0 - weff) ** 2
    sel = -4.5 * var
    drift = 1.5 * Ode * (-wa)
    dq = sel + drift
    q0 = 0.5 * (1 + 3 * weff)
    zmin, zacc, zinf = [], [], []
    lna = -np.log1p(zg)
    for k in range(0, len(ch), 4):
        q, we, E = hist(Om[k], h[k], w0[k], wa[k])
        zmin.append(zg[np.argmin(q)])
        zacc.append(first_cross(zg, q))
        u = np.log(1 + we) - np.log(E)
        du = np.gradient(u, lna)
        zinf.append(first_cross(zg, du))
    p = np.percentile(q0, [50, 16, 84])
    print(f"{combo:18s} {len(ch):5d} {np.mean(dq > 0):8.3f} {p[0]:+.3f} [{p[1]:+.3f},{p[2]:+.3f}] {np.median(sel):7.3f} {np.median(drift):7.3f} "
          f"{np.median(zmin):7.2f} {np.nanmedian(zacc):6.3f} {np.nanmedian(zinf):6.3f}")
    if combo == 'BAO+CMB':
        # bootstrap spread of P for a 600-sample subset (the paper uses 600)
        rng = np.random.default_rng(1)
        ps = [np.mean(dq[rng.choice(len(dq), 600, replace=False)] > 0) for _ in range(200)]
        print(f"   600-sample subsets: P = {np.mean(ps):.3f} +- {np.std(ps):.3f}; P(q0 > 0) = {np.mean(q0 > 0):.3f}; "
              f"w0 = {np.median(w0):.2f}, wa = {np.median(wa):.2f}, Om = {np.median(Om):.3f}")
    if combo == 'BAO+CMB+SN':
        rng = np.random.default_rng(1)
        ps = [np.mean(dq[rng.choice(len(dq), 600, replace=False)] > 0) for _ in range(200)]
        print(f"   600-sample subsets: P = {np.mean(ps):.3f} +- {np.std(ps):.3f}; P(drift > 0) = {np.mean(drift > 0):.3f}; P(wa<0) = {np.mean(wa < 0):.3f}")
