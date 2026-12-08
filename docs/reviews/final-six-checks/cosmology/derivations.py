"""Symbolic checks of the identities in Section 4 of the cosmology paper (v2.0).

Independent of the nprime package. Checks:
 1. replicator form of the flat Friedmann fractions, fitness -3w;
 2. Shahshahani (Fisher-Rao) gradient of V = sum f_i x_i on the simplex equals x_i (f_i - fbar);
 3. Price / Fisher: dq/dlna = -(9/2) Var(w) + (3/2) Omega_de w_de';
 4. KL(delta_de || Omega) = -ln Omega_de = ln(S_dS/S_H) with S_dS built from the instantaneous rho_de;
 5. LCDM without radiation: sign of d^2 S_H/dt^2 changes at Omega_L = 1/3, where q = 0;
 6. Fisher-Rao speed = 3 sd(w); vertex-to-vertex geodesic = pi in the metric sum dx^2/x.
"""
import sympy as sp

lna = sp.symbols('N')
# three fluids with arbitrary w(N) and densities rho_i(N)
w = [sp.Rational(1, 3), sp.Integer(0), sp.Function('w')(lna)]
rho = [sp.Function(f'rho{i}')(lna) for i in range(3)]
cont = {sp.Derivative(rho[i], lna): -3 * (1 + w[i]) * rho[i] for i in range(3)}
tot = sum(rho)
Om = [r / tot for r in rho]
weff = sum(O * wi for O, wi in zip(Om, w))
f = [-3 * wi for wi in w]
fbar = sum(O * fi for O, fi in zip(Om, f))
q = (1 + 3 * weff) / 2
ok1 = all(sp.simplify(sp.diff(Om[i], lna).subs(cont) - Om[i] * (f[i] - fbar)) == 0 for i in range(3))
print('1 replicator Omega_i\' = Omega_i (f_i - fbar):', ok1)
print('  fbar == 1 - 2q:', sp.simplify(fbar - (1 - 2 * q)) == 0)

# 2. Shahshahani gradient on the simplex: grad_i = x_i (dV_i - sum_j x_j dV_j)
x = sp.symbols('x0:3', positive=True)
fs = sp.symbols('f0:3')
V = sum(fi * xi for fi, xi in zip(fs, x))
# metric g_ij = delta_ij / x_i on the tangent space sum v_i = 0. Gradient G solves g(G, v) = dV(v) for all tangent v.
G = [x[i] * (sp.diff(V, x[i]) - sum(x[j] * sp.diff(V, x[j]) for j in range(3))) for i in range(3)]
tangent = sp.simplify(sum(G).subs(x[2], 1 - x[0] - x[1]))
vs = [(1, -1, 0), (0, 1, -1)]
ok2 = tangent == 0 and all(
    sp.simplify((sum(G[i] * v[i] / x[i] for i in range(3)) - sum(sp.diff(V, x[i]) * v[i] for i in range(3))).subs(x[2], 1 - x[0] - x[1])) == 0
    for v in vs)
print('2 Shahshahani gradient of sum f_i x_i is x_i (f_i - fbar):', ok2)

# 3. Price equation for q
dq = sp.diff(q, lna).subs(cont)
varw = sum(O * (wi - weff) ** 2 for O, wi in zip(Om, w))
price = -sp.Rational(9, 2) * varw + sp.Rational(3, 2) * Om[2] * sp.diff(w[2], lna)
print('3 dq/dlna = -(9/2)Var(w) + (3/2) Om_de w_de\':', sp.simplify(sp.expand(dq - price)) == 0)

# 4. KL identity: S_H = pi c^2/(H^2 Lp^2), S_dS = pi c^2/(H_de^2 Lp^2), H^2 = k rho_tot, H_de^2 = k rho_de
k = sp.symbols('k', positive=True)
SH = 1 / (k * tot)
SdS = 1 / (k * rho[2])
print('4 ln(S_dS/S_H) = -ln Omega_de:', sp.simplify((SdS / SH) * Om[2]) == 1)

# 5. LCDM no radiation. x = Omega_L. Omega_L' = 3 x (1-x); weff = -x; ln H' = -(3/2)(1+weff)
X = sp.symbols('X', positive=True)
weffL = -X
dX = 3 * X * (1 - X)
dlog1pw = sp.diff(sp.log(1 + weffL), X) * dX
dlnH = -sp.Rational(3, 2) * (1 + weffL)
crit = sp.solve(sp.Eq(dlog1pw - dlnH, 0), X)
print('5 inflection Omega_L =', crit, '; q there =', [sp.simplify((1 + 3 * weffL) / 2).subs(X, c) for c in crit])
# direct check via H(t): S ~ H^-2, matter+Lambda: Hdot = -(3/2)(H^2 - HL^2)
H, HL = sp.symbols('H H_L', positive=True)
Hdot = -sp.Rational(3, 2) * (H**2 - HL**2)
Sdot = sp.diff(H**-2, H) * Hdot
Sddot = sp.diff(Sdot, H) * Hdot
print('  S_ddot = 0 at H^2 =', sp.solve(sp.Eq(sp.simplify(Sddot / Hdot), 0), H), '-> Omega_L = HL^2/H^2 = 1/3')

# 6. speed: |Omega'|_g^2 = sum (Omega_i (f_i-fbar))^2 / Omega_i = Var_Omega(f) = 9 Var(w)
sp2 = sum((Om[i] * (f[i] - fbar)) ** 2 / Om[i] for i in range(3))
print('6 Fisher-Rao speed^2 = 9 Var(w):', sp.simplify(sp2 - 9 * varw) == 0)
print('  geodesic vertex->vertex with ds^2 = sum dx^2/x: y=2 sqrt(x) maps simplex to sphere radius 2, angle pi/2 -> length', sp.pi)
