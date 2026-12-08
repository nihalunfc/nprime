"""Independent checks for flagship v1.5 (no import of nprime). Writes check_v15.json."""
import json, math, numpy as np
from scipy import integrate, optimize, stats, special
rng = np.random.default_rng(15)
G = 0.5772156649015329
out = {}
H = lambda d: sum(1.0/k for k in range(1, d+1))

# (a) d random ticks on a circle: E[-sum L ln L] = H_d - 1
a = {}
for d in (2, 5, 20):
    L = rng.dirichlet(np.ones(d), size=200000)
    v = -(L*np.log(L)).sum(1)
    a[d] = dict(mc=float(v.mean()), se=float(v.std()/math.sqrt(len(v))), exact=H(d)-1)
out['random_ticks'] = a

# (b) Haar random d-level clock, phase reading: E <f ln f> = ln d - Q_d
b = {}
for d in (4, 16):
    th = np.linspace(0, 2*np.pi, 2048, endpoint=False)
    E = np.exp(1j*np.outer(th, np.arange(d)))/math.sqrt(d)
    psi = rng.normal(size=(40000, d))+1j*rng.normal(size=(40000, d)); psi /= np.linalg.norm(psi, axis=1)[:, None]
    f = d*np.abs(psi@E.conj().T)**2
    vals = np.mean(f*np.log(np.where(f > 0, f, 1)), 1)
    b[d] = dict(mc=float(vals.mean()), se=float(vals.std()/math.sqrt(len(vals))), exact=math.log(d)-(H(d)-1))
out['haar_clock'] = b

# (c) ideal clock: I = <f ln f>, f = |P|^2/d, exact 2Q_d - ln d
c = {}
for d in (2, 3, 8, 64, 512):
    M = 200000
    t = (np.arange(M)+0.5)/M*2*np.pi
    z = np.exp(1j*t)
    P = np.where(np.abs(z-1) > 1e-12, (1-z**d)/(1-z), d)
    f = np.abs(P)**2/d
    I = float(np.mean(f*np.log(np.where(f > 1e-300, f, 1))))
    c[d] = dict(quad=I, exact=2*(H(d)-1)-math.log(d), NT_over_d=math.exp(I)/d)
c['limit_ratio'] = math.exp(2*(G-1))
out['ideal_clock'] = c

# (d) price function F(lam) = exp I(s; X), s ~ U(0,1), X ~ N(lam s, s); F(0), 2 F^-1(2)^2
def F(lam, n=1500):
    s = (np.arange(n)+0.5)/n
    x = np.linspace(-8, lam+8, 6000)
    px = (np.exp(-(x[None, :]-lam*s[:, None])**2/(2*s[:, None]))/np.sqrt(2*np.pi*s[:, None]))
    pbar = px.mean(0)
    dx = x[1]-x[0]
    hx = -np.sum(pbar*np.log(np.where(pbar > 1e-300, pbar, 1)))*dx
    hxs = np.mean(0.5*np.log(2*np.pi*np.e*s))
    return math.exp(hx-hxs)
F0 = F(0.0)
lam2 = optimize.brentq(lambda l: F(l)-2.0, 0.5, 10)
out['price'] = dict(F0=F0, lam_for_2=lam2, Sigma_min_2=2*lam2**2, offset_at_40=F(40.0)-40/math.sqrt(2*math.pi))
out['unruh_area_lp2'] = 4*2*lam2**2

# (e) sandwich: Poisson counter (mean 60) on accelerated worldline, aT=3
def I_counter(svals, mu=60):
    kmax = 200
    k = np.arange(kmax)
    P = stats.poisson.pmf(k[None, :], mu*svals[:, None]+1e-300)
    Pbar = P.mean(0)
    Hb = -np.sum(Pbar*np.log(np.where(Pbar > 0, Pbar, 1)))
    Hc = np.mean(-np.sum(P*np.log(np.where(P > 0, P, 1)), 1))
    return Hb-Hc
n = 4000
u = (np.arange(n)+0.5)/n
aT = 3.0
I_proper = I_counter(u)
s_coord = np.arcsinh(aT*u)/np.arcsinh(aT)
I_coord = I_counter(s_coord)
sup = (aT/np.arcsinh(aT))  # max of (ds/du)^-1 ... density ratio sup p/q at u=0
out['sandwich'] = dict(lnNT_proper=I_proper, lnNT_coord=I_coord, density_ratio_sup=float(sup))

# (f) free-energy price on random relaxations: I(t;X_t) <= beta <F(p_t) - F_eq> = <D(p_t||pi)>
viol, ratios = 0, []
for _ in range(400):
    m = rng.integers(2, 9)
    Eg = rng.uniform(0, 3, m); beta = rng.uniform(0.2, 3)
    pi = np.exp(-beta*Eg); pi /= pi.sum()
    W = rng.uniform(0.1, 2, (m, m))
    Q = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            if i != j:
                Q[j, i] = W[i, j]*min(1, pi[j]/pi[i])   # Metropolis: detailed balance
    Q -= np.diag(Q.sum(0))
    p0 = rng.dirichlet(np.ones(m))
    T = rng.uniform(0.2, 5)
    ts = np.linspace(0, T, 200)
    from scipy.linalg import expm
    pts = np.array([expm(Q*t)@p0 for t in ts])
    pbar = pts.mean(0)
    I = np.mean(np.sum(pts*np.log(pts/pbar), 1))
    Dpi = np.mean(np.sum(pts*np.log(pts/pi), 1))
    if I > Dpi+1e-12: viol += 1
    ratios.append(I/Dpi if Dpi > 0 else 1)
out['free_energy_price'] = dict(violations=viol, median_ratio=float(np.median(ratios)), max_ratio=float(np.max(ratios)))

# (g) quantum record law: e^E for KMS Gram r^|k-l|
def eE(N, p):
    r = math.sqrt(1-p); k = np.arange(N+1)
    G = r**np.abs(k[:, None]-k[None, :])
    lam = np.linalg.eigvalsh(G)/(N+1); lam = lam[lam > 1e-15]
    return math.exp(-np.sum(lam*np.log(lam)))
out['record_law'] = dict(N1000_p01=eE(1000, 0.1), law=1+1000*0.1,
                         dephasing={str(gt): eE(3000, 1-math.exp(-2*gt/3000))-1 for gt in (0.1, 1, 5, 20)})
# (h) resonator ratio and circadian counts (closed forms)
Q, w, E_, T_, kB = 50.0, 2.0, 3.0, 1.5, 1.0
Dphi = w*kB*T_/(4*Q*E_); sig = w*E_/(Q*T_)
out['resonator_ratio_over_2Q'] = math.sqrt((w**2/Dphi)/(sig/kB))/(2*Q)
out['circadian_counter'] = {str(T): math.sqrt(math.pi*T*166) for T in (1, 10)}

json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
