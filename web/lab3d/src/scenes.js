// N Prime 3D lab: the scenes. Each build(ctx, view) recomputes only what the camera can see,
// at full detail when that fits the point budget and as aggregated density cells when it does not.
import * as M from './math.js';

export const BUDGET = 700_000; // points drawn per layer before switching to density cells
export const fmt = (n) => Math.round(n).toLocaleString('en-US');
export const log10fmt = (n) => (n >= 1e4 ? '10^' + Math.log10(n).toFixed(1).replace('.0', '') + ' (' + fmt(n) + ')' : fmt(n));

// colour helpers
export function hsl(h, s, l) { // h in [0,1)
  const a = s * Math.min(l, 1 - l); const f = (n) => { const k = (n + h * 12) % 12; return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
  return [f(0), f(8), f(4)];
}
export const hex = (h) => [((h >> 16) & 255) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255];
export const C = { prime: hex(0xffd27a), blue: hex(0x4f9dff), orange: hex(0xff8c42), green: hex(0x3ddc97), pink: hex(0xff6fae), violet: hex(0xa48bff), grey: hex(0x59606f), red: hex(0xff5a5a), white: hex(0xe8e8ec) };
export function diverging(z) { // z in standard units: blue deficit, red excess
  const t = Math.max(-1, Math.min(1, z / 3));
  return t >= 0 ? [0.85 + 0.15 * t, 0.85 - 0.6 * t, 0.85 - 0.65 * t] : [0.85 + 0.6 * t, 0.85 + 0.35 * t, 0.85 - 0.1 * t];
}

// cached sieves
const cache = {};
export function sieveTo(n) { if (!cache.s || cache.s.n < n) cache.s = M.sieve(Math.max(n, 1e6)); return cache.s; }
function omegaTo(n) { // Omega(k) (prime factors with multiplicity) for k <= n
  if (cache.om && cache.om.length > n) return cache.om;
  const om = new Uint8Array(n + 1), ps = M.primesUpTo(n);
  for (const p of ps) for (let q = p; q <= n; q *= p) for (let k = q; k <= n; k += q) om[k]++;
  return (cache.om = om);
}

// aggregate a large set of 3D integer points into cubic cells
function cells(pos, count, cell) {
  const map = new Map();
  for (let i = 0; i < count; i++) {
    const x = Math.floor(pos[3 * i] / cell), y = Math.floor(pos[3 * i + 1] / cell), z = Math.floor(pos[3 * i + 2] / cell);
    const k = x + ',' + y + ',' + z; map.set(k, (map.get(k) || 0) + 1);
  }
  return map;
}

// ============================================================== helix
const helix = {
  title: 'Residue helix',
  blurb: 'Every integer n sits on a helix that turns once every m steps: angle 2πn/m, height n/m. Each vertical line is one residue class n ≡ r (mod m). Primes (gold) can only live on the φ(m) lines with gcd(r, m) = 1; Dirichlet\'s theorem says they share them equally in the long run.',
  params: [
    { id: 'm', label: 'Modulus m (turn length)', type: 'select', value: '30', camera: true, options: [['6', '6'], ['10', '10'], ['30', '30'], ['44', '44 (Sacks/polar arms)'], ['210', '210'], ['710', '710 (polar plot arms)'], ['2310', '2310']] },
    { id: 'N', label: 'Integers up to N', min: 3, max: 8, step: 0.1, log: true, value: 1_000_000, fmt: log10fmt },
    { id: 'pitch', label: 'Height of one turn', min: 0.05, max: 3, step: 0.05, value: 0.6, camera: true },
    { id: 'col', label: 'Colour primes', type: 'select', value: 'gold', options: [['gold', 'All gold'], ['class', 'One colour per line (the cylinder on Seeing primes)']] },
  ],
  layers: [
    { id: 'primes', label: 'Primes (exact) or prime density per line', color: '#ffd27a' },
    { id: 'comp', label: 'Composites (shown when zoomed in)', color: '#59606f' },
    { id: 'lines', label: 'Residue lines: coprime (green), blocked (red)', color: '#3ddc97' },
  ],
  findings: [
    'All primes above m\'s prime factors fall on the coprime lines; the red lines hold none. This is the "fold": the integers wrap onto a circle of m classes and primes occupy a fixed subset.',
    'In density mode the coprime lines look equally bright, as Dirichlet\'s theorem predicts; the small differences between them are prime races (see the Chebyshev race scene).',
    'With m = 44 or 710 the same picture explains the spiral arms of the polar plot: 710/113 ≈ 2π.',
  ],
  camera: (p) => { const m = +p.m, R = m / (2 * Math.PI); const H = Math.min(p.N / m * p.pitch, R * 3); return { pos: [R * 3.4, H * 0.75, R * 3.4], target: [0, H * 0.5, 0] }; },
  build(ctx, v) {
    const m = +ctx.params.m, N = ctx.params.N, pitch = ctx.params.pitch, R = m / (2 * Math.PI);
    const s = sieveTo(N);
    const y0 = Math.max(0, v.target.y - v.radius * 1.2), y1 = v.target.y + v.radius * 1.2;
    const n0 = Math.max(1, Math.floor(y0 / pitch * m)), n1 = Math.min(N, Math.ceil(y1 / pitch * m));
    ['primes', 'comp', 'lines'].forEach(ctx.clear);
    const ang = (r) => 2 * Math.PI * r / m;
    const units = []; for (let r = 0; r < m; r++) if (M.gcd(r, m) === 1) units.push(r);
    // guide lines over the whole range
    const lp = [], lc = []; const H = N / m * pitch;
    for (let r = 0; r < m; r++) { const u = M.gcd(r, m) === 1; const c = u ? C.green : C.red; lp.push(R * Math.cos(ang(r)), 0, R * Math.sin(ang(r)), R * Math.cos(ang(r)), H, R * Math.sin(ang(r))); lc.push(...c, ...c); }
    ctx.lines('lines', lp, lc, { segments: true, opacity: 0.35 });
    let cnt = 0; for (let n = n0; n <= n1; n++) if (s.isP(n)) cnt++;
    if (cnt <= BUDGET) {
      const pos = new Float32Array(cnt * 3), col = new Float32Array(cnt * 3), ids = new Float64Array(cnt); let i = 0;
      const byClass = ctx.params.col === 'class', uix = new Map(units.map((r, j) => [r, j]));
      const clr = (r) => (byClass && uix.has(r) ? hsl(uix.get(r) / units.length, 0.8, 0.62) : C.prime);
      for (let n = n0; n <= n1; n++) if (s.isP(n)) { const a = ang(n % m); pos.set([R * Math.cos(a), n / m * pitch, R * Math.sin(a)], 3 * i); col.set(clr(n % m), 3 * i); ids[i++] = n; }
      ctx.points('primes', pos, col, { size: Math.min(0.9, pitch * 0.8, 2 * Math.PI * R / m * 0.8), minPx: 2, label: (k) => `n = ${fmt(ids[k])}, prime\n≡ ${ids[k] % m} (mod ${m})` });
      if (n1 - n0 < 150_000) {
        const nc = n1 - n0 + 1 - cnt, cp = new Float32Array(nc * 3), cc = new Float32Array(nc * 3), ci = new Float64Array(nc); let j = 0;
        for (let n = n0; n <= n1; n++) if (!s.isP(n)) { const a = ang(n % m); cp.set([R * Math.cos(a), n / m * pitch, R * Math.sin(a)], 3 * j); cc.set(C.grey, 3 * j); ci[j++] = n; }
        ctx.points('comp', cp, cc, { size: Math.min(0.5, pitch * 0.5, 2 * Math.PI * R / m * 0.5), minPx: 1, label: (k) => `n = ${fmt(ci[k])}, composite\n≡ ${ci[k] % m} (mod ${m})` });
      }
      return `exact mode: ${fmt(cnt)} primes with ${fmt(n0)} ≤ n ≤ ${fmt(n1)}`;
    }
    // density mode: counts per (residue, height bin), coloured by excess over the line average
    const bins = 400, per = (n1 - n0 + 1) / bins;
    const counts = new Float64Array(m * bins);
    for (let n = n0; n <= n1; n++) if (s.isP(n)) counts[(n % m) * bins + Math.min(bins - 1, Math.floor((n - n0) / per))]++;
    const pos = [], col = [], lab = [];
    for (let b = 0; b < bins; b++) {
      let tot = 0; for (const r of units) tot += counts[r * bins + b];
      const mean = tot / units.length;
      for (const r of units) {
        const c = counts[r * bins + b], z = mean > 0 ? (c - mean) / Math.sqrt(mean) : 0;
        const nmid = n0 + (b + 0.5) * per;
        pos.push(R * Math.cos(ang(r)), nmid / m * pitch, R * Math.sin(ang(r))); col.push(...diverging(z)); lab.push(`residue ${r} mod ${m}, n ≈ ${fmt(nmid)}\n${fmt(c)} primes in this bin (line average ${mean.toFixed(1)})`);
      }
    }
    ctx.points('primes', pos, col, { size: Math.max(per / m * pitch, 2 * Math.PI * R / m * 0.6), minPx: 3, label: (k) => lab[k] });
    return `density mode: ${fmt(cnt)} primes in view, ${bins} bins per line\nwhite = line average, red = more primes, blue = fewer (in √count units)`;
  },
};

// ============================================================== Ulam cube
const ulamCube = {
  title: 'Ulam cube',
  blurb: 'The Ulam spiral lifted to 3D: the integers fill cubic shells around 1 at the centre, shell k holding the numbers from (2k−1)³+1 to (2k+1)³. Gold dots are primes. Zoomed out, cells show the prime density relative to 1/ln n, so lines and planes richer in primes stand out.',
  params: [
    { id: 'R', label: 'Shells (cube half-width)', min: 10, max: 150, step: 1, value: 60, camera: true },
    { id: 'cut', label: 'Cut-away', type: 'select', value: 'half', options: [['none', 'Whole cube'], ['half', 'Half (x ≥ 0)'], ['octant', 'Remove one octant'], ['slab', 'Thin slab |z| ≤ 1']] },
  ],
  layers: [
    { id: 'primes', label: 'Primes / relative prime density', color: '#ffd27a' },
    { id: 'axes', label: 'Axes', color: '#59606f' },
  ],
  findings: [
    'Within one ring of a layer the numbering is the 2D Ulam spiral, so each z-slice repeats Ulam\'s diagonal streaks.',
    'Across the cube, streaks run along lines where n is a polynomial of degree 2 or 3 in the step. Their brightness should follow the Bateman–Horn constant of that polynomial, as the 2D diagonals do (hypothesis H2, r = 0.9999); for the cubic lines this is still a conjecture, and a test we plan to run.',
    'The streaks are a property of the numbering, not a hidden 3D shape of the primes: change the shell order and they move.',
  ],
  camera: (p) => ({ pos: [p.R * 1.6, p.R * 1.2, p.R * 2.0] }),
  build(ctx, v) {
    const Rm = ctx.params.R, cut = ctx.params.cut;
    ['primes', 'axes'].forEach(ctx.clear);
    ctx.lines('axes', [-Rm, 0, 0, Rm, 0, 0, 0, -Rm, 0, 0, Rm, 0, 0, 0, -Rm, 0, 0, Rm], 0x59606f, { segments: true, opacity: 0.5 });
    const h = Math.max(6, Math.ceil(v.radius * 0.75));
    const cx = Math.round(v.target.x), cy = Math.round(v.target.y), cz = Math.round(v.target.z);
    const lo = (c) => Math.max(-Rm, c - h), hi = (c) => Math.min(Rm, c + h);
    const s = sieveTo((2 * Rm + 1) ** 3);
    const keep = (x, y, z) => cut === 'none' || (cut === 'half' && x >= 0) || (cut === 'octant' && !(x > 0 && y > 0 && z > 0)) || (cut === 'slab' && Math.abs(z) <= 1);
    const pos = [], ids = [];
    for (let x = lo(cx); x <= hi(cx); x++) for (let y = lo(cy); y <= hi(cy); y++) for (let z = lo(cz); z <= hi(cz); z++) {
      if (!keep(x, y, z)) continue; const n = M.ulamCubeN(x, y, z); if (s.isP(n)) { pos.push(x, y, z); ids.push(n); }
    }
    const cnt = ids.length;
    if (cnt <= BUDGET) {
      const col = new Float32Array(cnt * 3);
      for (let i = 0; i < cnt; i++) { const k = Math.max(Math.abs(pos[3 * i]), Math.abs(pos[3 * i + 1]), Math.abs(pos[3 * i + 2])); col.set(hsl(0.13 - 0.1 * k / Rm, 0.9, 0.62), 3 * i); }
      ctx.points('primes', pos, col, { size: 0.7, minPx: 1.6, label: (k) => `n = ${fmt(ids[k])} (prime)\nat (${pos[3 * k]}, ${pos[3 * k + 1]}, ${pos[3 * k + 2]})` });
      return `exact mode: ${fmt(cnt)} primes in a box of half-width ${h}`;
    }
    const cell = Math.ceil(Math.cbrt(cnt / BUDGET * 6));
    // expected primes per cell: sum over its lattice points of 1/ln n (integers only)
    const obs = cells(pos, cnt, cell), exp = new Map();
    for (let x = lo(cx); x <= hi(cx); x++) for (let y = lo(cy); y <= hi(cy); y++) for (let z = lo(cz); z <= hi(cz); z++) {
      if (!keep(x, y, z)) continue; const n = M.ulamCubeN(x, y, z); if (n < 3) continue;
      const k = Math.floor(x / cell) + ',' + Math.floor(y / cell) + ',' + Math.floor(z / cell); exp.set(k, (exp.get(k) || 0) + 1 / Math.log(n));
    }
    const P = [], Cc = [], L = [];
    for (const [k, e] of exp) { const o = obs.get(k) || 0; const [x, y, z] = k.split(',').map(Number); const zz = (o - e) / Math.sqrt(e); P.push((x + 0.5) * cell, (y + 0.5) * cell, (z + 0.5) * cell); Cc.push(...diverging(zz)); L.push(`cell of ${cell}³ at (${x * cell}, ${y * cell}, ${z * cell})\n${o} primes, ${e.toFixed(1)} expected from 1/ln n`); }
    ctx.points('primes', P, Cc, { size: cell * 0.9, minPx: 2, label: (k) => L[k] });
    return `density mode: ${fmt(cnt)} primes in view, cells of ${cell}³\nred = more primes than 1/ln n predicts, blue = fewer`;
  },
};

// ============================================================== Sacks with Omega sheets
const sacks = {
  title: 'Sacks spiral, folded into sheets',
  blurb: 'The Sacks spiral puts n at radius √n and angle 2π√n, so perfect squares line up on one ray. Here each integer is also lifted to the height of Ω(n), its number of prime factors counted with multiplicity. The integers fall into flat sheets: primes (Ω = 1), semiprimes (Ω = 2), and so on. Each sheet shows its own curves.',
  params: [
    { id: 'N', label: 'Integers up to N', min: 3, max: 7, step: 0.1, log: true, value: 100_000, fmt: log10fmt, camera: true },
    { id: 'gap', label: 'Distance between sheets', min: 0, max: 200, step: 1, value: 90 },
    { id: 'euler', label: 'Mark n² + n + 41 values', type: 'check', value: true },
  ],
  layers: [
    { id: 'o1', label: 'Ω = 1: primes', color: '#ffd27a' },
    { id: 'o2', label: 'Ω = 2: semiprimes', color: '#4f9dff' },
    { id: 'o3', label: 'Ω = 3', color: '#3ddc97' },
    { id: 'o4', label: 'Ω ≥ 4', color: '#a48bff', on: false },
    { id: 'eu', label: 'Euler n² + n + 41 (prime ring, composite cross)', color: '#ff6fae' },
  ],
  findings: [
    'The curves that make the 2D Sacks spiral striking are quadratic polynomials n = k² + bk + c; each one appears on every sheet, with different brightness.',
    'The prime sheet thins out like 1/ln n; the semiprime sheet thins like ln ln n / ln n, so it becomes the densest sheet at moderate sizes.',
    'Seen this way the integers are a stack of interleaved "manifolds" (sheets) labelled by Ω. The sheets are a property of multiplication, which is exactly what any prime pattern has to come from.',
  ],
  camera: (p) => { const r = Math.sqrt(p.N); return { pos: [0, -r * 1.9, r * 1.1], target: [0, 0, r * 0.35], up: [0, 0, 1] }; },
  build(ctx, v) {
    const N = ctx.params.N, gap = ctx.params.gap * Math.sqrt(N) / 300;
    const om = omegaTo(N);
    ['o1', 'o2', 'o3', 'o4', 'eu'].forEach(ctx.clear);
    // visible annulus in the plane around the target
    const tx = v.target.x, ty = v.target.y, rad = v.radius * 1.3;
    const rc = Math.hypot(tx, ty);
    const r0 = Math.max(0, rc - rad), r1 = Math.min(Math.sqrt(N), rc + rad);
    const n0 = Math.max(2, Math.floor(r0 * r0)), n1 = Math.min(N, Math.ceil(r1 * r1));
    const per = { 1: [], 2: [], 3: [], 4: [] }, ids = { 1: [], 2: [], 3: [], 4: [] };
    for (let n = n0; n <= n1; n++) {
      const r = Math.sqrt(n), a = 2 * Math.PI * r, x = r * Math.cos(a), y = r * Math.sin(a);
      if ((x - tx) ** 2 + (y - ty) ** 2 > rad * rad) continue;
      const o = Math.min(4, om[n]); per[o].push(x, y, (om[n] - 1) * gap); ids[o].push(n);
    }
    const colors = { 1: C.prime, 2: C.blue, 3: C.green, 4: C.violet };
    let msg = [];
    const step = Math.max(1, Math.ceil(ids[2].length / BUDGET));
    for (const o of [1, 2, 3, 4]) {
      let P = per[o], I = ids[o];
      if (I.length > BUDGET) { const k = Math.ceil(I.length / BUDGET); const P2 = [], I2 = []; for (let i = 0; i < I.length; i += k) { P2.push(P[3 * i], P[3 * i + 1], P[3 * i + 2]); I2.push(I[i]); } P = P2; I = I2; msg.push(`Ω=${o}: every ${k}th shown`); }
      const col = new Float32Array(I.length * 3); for (let i = 0; i < I.length; i++) col.set(colors[o], 3 * i);
      ctx.points('o' + o, P, col, { size: 0.55, minPx: 1.5, label: (k) => `n = ${fmt(I[k])}, Ω(n) = ${om[I[k]]}` });
    }
    if (ctx.params.euler) {
      const P = [], Cc = [], I = [];
      for (let k = 0; ; k++) { const n = k * k + k + 41; if (n > n1) break; if (n < n0) continue; const r = Math.sqrt(n), a = 2 * Math.PI * r; P.push(r * Math.cos(a), r * Math.sin(a), (om[n] - 1) * gap + 0.01); Cc.push(...(om[n] === 1 ? C.pink : C.red)); I.push([k, n]); }
      ctx.points('eu', P, Cc, { size: 1.3, minPx: 3, label: (j) => `Euler k = ${I[j][0]}: ${fmt(I[j][1])} (${om[I[j][1]] === 1 ? 'prime' : 'composite, Ω = ' + om[I[j][1]]})` });
    }
    void step;
    return `n from ${fmt(n0)} to ${fmt(n1)} in view\nprimes ${fmt(ids[1].length)}, semiprimes ${fmt(ids[2].length)}, Ω=3 ${fmt(ids[3].length)}, Ω≥4 ${fmt(ids[4].length)}` + (msg.length ? '\n' + msg.join(', ') + ' (zoom in for all)' : '');
  },
};

// ============================================================== residue torus
const torus = {
  title: 'Residue torus',
  blurb: 'By the Chinese remainder theorem, n mod a·b is the same as the pair (n mod a, n mod b) when gcd(a, b) = 1, so the integers wind around a torus: one turn every a steps the long way and every b steps the short way. Each cell is one residue class. Its size and colour show how many primes up to X landed there.',
  params: [
    { id: 'ab', label: 'Torus a × b', type: 'select', value: '7x30', camera: true, options: [['5x6', '5 × 6 = 30 cells'], ['7x30', '7 × 30 = 210 cells'], ['11x210', '11 × 210 = 2,310 cells'], ['13x2310', '13 × 2310 = 30,030 cells'], ['10x9', '10 × 9 = 90 cells']] },
    { id: 'X', label: 'Primes up to X', min: 3, max: 8, step: 0.1, log: true, value: 10_000_000, fmt: log10fmt },
    { id: 'mode', label: 'Colour', type: 'select', value: 'bias', options: [['bias', 'Race: excess over the class average'], ['count', 'Count'], ['walk', 'Walk: first primes in order']] },
  ],
  layers: [
    { id: 'cells', label: 'Classes holding primes', color: '#ffd27a' },
    { id: 'empty', label: 'Classes that can hold at most one prime', color: '#ff5a5a' },
    { id: 'surf', label: 'Torus surface', color: '#2a3550' },
    { id: 'walk', label: 'Path of the first primes', color: '#ff6fae', on: false },
  ],
  findings: [
    'Primes live only on the φ(ab) cells coprime to ab; every other cell holds at most one prime (a prime factor of ab itself). This is the strongest "manifold" structure the primes have, and it is exact.',
    'The coprime cells fill evenly (Dirichlet). The counts are more even than independent random placement would give: χ² p ≈ 1 at X = 10⁸ for 210 cells (result M5).',
    'The race colour ranks the coprime cells by their count (in units of the observed spread): classes that are not squares mod ab tend to lead, which is Chebyshev\'s bias.',
  ],
  camera: () => ({ pos: [0, 26, 30] }),
  static: true,
  build(ctx) {
    const [a, b] = ctx.params.ab.split('x').map(Number), X = ctx.params.X, m = a * b;
    ['cells', 'empty', 'surf', 'walk'].forEach(ctx.clear);
    const Rr = 10, rr = 3.6;
    const T = (u, w, lift = 0) => [(Rr + (rr + lift) * Math.cos(w)) * Math.cos(u), (rr + lift) * Math.sin(w), (Rr + (rr + lift) * Math.cos(w)) * Math.sin(u)];
    const { THREE } = ctx;
    const tg = new THREE.TorusGeometry(Rr, rr * 0.97, 64, 160); tg.rotateX(Math.PI / 2);
    ctx.mesh('surf', tg, new THREE.MeshStandardMaterial({ color: 0x2a3550, roughness: 0.8, metalness: 0.1 }), 0);
    const s = sieveTo(X); const cnt = new Float64Array(m); const order = [];
    for (let n = 2; n <= X; n++) if (s.isP(n)) { cnt[n % m]++; if (order.length < 400) order.push(n); }
    let units = 0, sum = 0; for (let r = 0; r < m; r++) if (M.gcd(r, m) === 1) { units++; sum += cnt[r]; }
    let ss = 0; for (let r = 0; r < m; r++) if (M.gcd(r, m) === 1) ss += (cnt[r] - sum / units) ** 2;
    const mean = sum / units, sdObs = Math.sqrt(ss / units) || 1; const sq = new Set(); for (let r = 0; r < m; r++) if (M.gcd(r, m) === 1) sq.add((r * r) % m);
    const P = [], Cc = [], L = [], E = [], EC = [], EL = [];
    const cellSize = Math.min(2 * Math.PI * (Rr - rr) / a, 2 * Math.PI * rr / b) * 0.95;
    for (let r = 0; r < m; r++) {
      const u = 2 * Math.PI * (r % a) / a, w = 2 * Math.PI * (r % b) / b;
      if (M.gcd(r, m) !== 1) { E.push(...T(u, w, 0.05)); EC.push(...(cnt[r] ? C.orange : C.red)); EL.push(`class ${r} mod ${m} = (${r % a} mod ${a}, ${r % b} mod ${b})\nshares a factor with ${m}: ${cnt[r]} prime${cnt[r] === 1 ? '' : 's'}`); continue; }
      const z = (cnt[r] - mean) / sdObs;
      const col = ctx.params.mode === 'bias' ? diverging(z * 1.5) : hsl(0.12 - 0.12 * Math.min(1, cnt[r] / (mean * 1.05)), 0.9, 0.6);
      P.push(...T(u, w, 0.05 + 0.25 * Math.max(0, 1 + z / 3))); Cc.push(...col);
      L.push(`class ${r} mod ${m} = (${r % a} mod ${a}, ${r % b} mod ${b})\n${fmt(cnt[r])} primes ≤ ${fmt(X)} (average ${mean.toFixed(1)})${sq.has(r) ? '\nquadratic residue' : '\nnon-residue'}`);
    }
    ctx.points('cells', P, Cc, { size: cellSize, minPx: 4, label: (k) => L[k] });
    ctx.points('empty', E, EC, { size: cellSize * 0.5, minPx: 2, label: (k) => EL[k] });
    if (ctx.params.mode === 'walk' || ctx.layers.walk.visible) {
      const W = []; for (const p of order) { const r = p % m; W.push(...T(2 * Math.PI * (r % a) / a, 2 * Math.PI * (r % b) / b, 0.9)); }
      ctx.lines('walk', W, 0xff6fae, { opacity: 0.7 });
    }
    let mx = 0, mn = Infinity; for (let r = 0; r < m; r++) if (M.gcd(r, m) === 1) { mx = Math.max(mx, cnt[r]); mn = Math.min(mn, cnt[r]); }
    return `${fmt(sum)} primes on ${units} coprime cells of ${m}\nper cell min ${fmt(mn)}, max ${fmt(mx)}, spread ${((mx - mn) / mean * 100).toFixed(2)}% of the mean`;
  },
};

// ============================================================== Gaussian and Eisenstein
const gauss = {
  title: 'Gaussian and Eisenstein primes',
  blurb: 'Primes of the Gaussian integers a + bi (blue) and of the Eisenstein integers a + bω, ω = e^{2πi/3} (orange), on two sheets. Each point is lifted by its norm, so both sets lie on the same paraboloid z ∝ |w|² and you can separate them with the sheet gap. Pan anywhere: the primes are recomputed for the region you look at.',
  params: [
    { id: 'cx', label: 'Centre, real part', min: 0, max: 7, step: 0.01, log: true, value: 1, fmt: fmt, camera: true },
    { id: 'lift', label: 'Lift by norm (0 = flat)', min: 0, max: 1, step: 0.01, value: 0.5 },
    { id: 'gap', label: 'Sheet gap', min: 0, max: 80, step: 0.5, value: 30 },
  ],
  layers: [
    { id: 'g', label: 'Gaussian primes ℤ[i]', color: '#4f9dff' },
    { id: 'e', label: 'Eisenstein primes ℤ[ω]', color: '#ff8c42' },
    { id: 'ax', label: 'Real and imaginary axes', color: '#59606f' },
  ],
  findings: [
    'Gaussian primes have the 8-fold symmetry of the square lattice (units ±1, ±i and conjugation); Eisenstein primes have 12-fold symmetry (six units and conjugation).',
    'A rational prime p splits in ℤ[i] when p ≡ 1 (mod 4) and in ℤ[ω] when p ≡ 1 (mod 3); otherwise it stays prime and sits on the axes (or the 60° lines).',
    'The lift by norm puts every prime on a smooth paraboloid: a 2D manifold, but a trivial one. The pattern on it (no visible order, and gaps that keep growing) is the open "Gaussian moat" question.',
  ],
  camera: (p) => ({ pos: [p.cx, -110, 190], target: [p.cx, 0, 10], up: [0, 0, 1] }),
  build(ctx, v) {
    const lift = ctx.params.lift, gap = ctx.params.gap;
    ['g', 'e', 'ax'].forEach(ctx.clear);
    const h = Math.min(Math.max(20, Math.ceil(v.radius * 1.1)), 1200);
    const cx = Math.round(v.target.x), cy = Math.round(v.target.y);
    const nC = cx * cx + cy * cy;
    const zOf = (N) => lift * (N - nC) / (2 * h);
    const maxN = (Math.abs(cx) + h) ** 2 + (Math.abs(cy) + h) ** 2 + 2 * h * h;
    const isP = maxN < 2.5e8 ? sieveTo(maxN).isP : M.isPrime;
    ctx.lines('ax', [cx - h, 0, 0, cx + h, 0, 0, 0, cy - h, 0, 0, cy + h, 0], 0x59606f, { segments: true, opacity: 0.6 });
    const G = [], GI = [];
    for (let a = cx - h; a <= cx + h; a++) for (let b = cy - h; b <= cy + h; b++) if (M.isGaussianPrime(a, b, isP)) { G.push(a, b, zOf(a * a + b * b)); GI.push(a, b); }
    // Eisenstein a + b w at (a - b/2, b sqrt3/2)
    const E = [], EI = []; const s3 = Math.sqrt(3) / 2;
    const b0 = Math.floor((cy - h) / s3), b1 = Math.ceil((cy + h) / s3);
    for (let b = b0; b <= b1; b++) { const a0 = Math.floor(cx - h + b / 2), a1 = Math.ceil(cx + h + b / 2); for (let a = a0; a <= a1; a++) if (M.isEisensteinPrime(a, b, isP)) { const x = a - b / 2, y = b * s3; E.push(x, y, zOf(a * a - a * b + b * b) + gap); EI.push(a, b); } }
    const gc = new Float32Array(G.length), ec = new Float32Array(E.length);
    for (let i = 0; i < G.length / 3; i++) gc.set(C.blue, 3 * i); for (let i = 0; i < E.length / 3; i++) ec.set(C.orange, 3 * i);
    ctx.points('g', G, gc, { size: 0.75, minPx: 1.5, label: (k) => { const a = GI[2 * k], b = GI[2 * k + 1]; return `Gaussian prime ${a} ${b < 0 ? '−' : '+'} ${Math.abs(b)}i\nnorm ${fmt(a * a + b * b)}`; } });
    ctx.points('e', E, ec, { size: 0.75, minPx: 1.5, label: (k) => { const a = EI[2 * k], b = EI[2 * k + 1]; return `Eisenstein prime ${a} ${b < 0 ? '−' : '+'} ${Math.abs(b)}ω\nnorm ${fmt(a * a - a * b + b * b)}`; } });
    return `window centre ${fmt(cx)} + ${fmt(cy)}i, half-width ${h}\nGaussian primes ${fmt(G.length / 3)}, Eisenstein primes ${fmt(E.length / 3)}\nprimality: ${maxN < 2.5e8 ? 'sieve' : 'Miller–Rabin'} up to norm ${fmt(maxN)}`;
  },
};

// ============================================================== quaternions
const quat = {
  title: 'Quaternion primes (Lipschitz and Hurwitz)',
  blurb: 'A quaternion q = a + bi + cj + dk with integer coordinates is prime when its norm a² + b² + c² + d² is a prime number. Quaternions are four-dimensional, so we look at them two ways: a 3D slice at fixed a, or all quaternions of one prime norm p, which lie on a 3-sphere, projected stereographically into 3D.',
  params: [
    { id: 'mode', label: 'View', type: 'select', value: 'slice', camera: true, options: [['slice', 'Slice: fix the real part a'], ['shell', 'One prime norm p: the 3-sphere, projected']] },
    { id: 'a', label: 'Real part a (slice)', min: 0, max: 200, step: 1, value: 0 },
    { id: 'p', label: 'Prime norm p (shell)', min: 2, max: 3, step: 0.01, log: true, value: 101, fmt: fmt },
    { id: 'hur', label: 'Include Hurwitz half-integer quaternions', type: 'check', value: true },
  ],
  layers: [
    { id: 'lip', label: 'Lipschitz primes (integer coordinates)', color: '#3ddc97' },
    { id: 'hur', label: 'Hurwitz primes (all coordinates half-odd)', color: '#ff6fae' },
  ],
  findings: [
    'In a slice the primes sit on concentric spheres of radius √(p − a²): the picture is a set of shells, one per prime, so any structure is the structure of which radii are prime.',
    'Jacobi\'s four-square theorem says there are exactly 8(p + 1) Lipschitz quaternions of norm p; the shell view lets you count them (checked for all p ≤ 2000 in result M6).',
    'On one shell the points spread evenly over the 3-sphere (a theorem of Linnik and Malyshev type, proven via modular forms). The projection bunches them only because stereographic projection stretches space.',
  ],
  camera: (p) => (p.mode === 'slice' ? { pos: [60, 45, 70] } : { pos: [3.5, 2.5, 4] }),
  build(ctx, v) {
    ['lip', 'hur'].forEach(ctx.clear);
    const hur = ctx.params.hur;
    if (ctx.params.mode === 'shell') {
      let p = ctx.params.p; while (!M.isPrime(p)) p++;
      const r = Math.floor(Math.sqrt(p)); const L = [], LI = [], H = [], HI = []; const sp = Math.sqrt(p);
      const proj = (a, b, c, d) => { const s = 1 - a / sp; return [b / sp / s, c / sp / s, d / sp / s]; };
      for (let a = -r; a <= r; a++) for (let b = -r; b <= r; b++) for (let c = -r; c <= r; c++) {
        const rem = p - a * a - b * b - c * c; if (rem < 0) continue; const d = Math.round(Math.sqrt(rem)); if (d * d !== rem) continue;
        for (const dd of d === 0 ? [0] : [d, -d]) { if (a === r && a * a === p) continue; L.push(...proj(a, b, c, dd)); LI.push([a, b, c, dd]); }
      }
      if (hur) for (let a = -r - 1; a <= r; a++) for (let b = -r - 1; b <= r; b++) for (let c = -r - 1; c <= r; c++) {
        const A = a + 0.5, B = b + 0.5, Cc = c + 0.5; const rem = p - A * A - B * B - Cc * Cc; if (rem < 0) continue; const D = Math.sqrt(rem);
        if (Math.abs(D - Math.floor(D) - 0.5) > 1e-9) continue; for (const dd of [D, -D]) { H.push(...proj(A, B, Cc, dd)); HI.push([A, B, Cc, dd]); }
      }
      const fl = (x) => [...x]; void fl;
      ctx.points('lip', L, new Float32Array(L.length).map((_, i) => C.green[i % 3]), { size: 0.06, minPx: 2.5, label: (k) => `q = ${LI[k].join(', ')}\nnorm ${p}` });
      ctx.points('hur', H, new Float32Array(H.length).map((_, i) => C.pink[i % 3]), { size: 0.06, minPx: 2.5, label: (k) => `q = ${HI[k].join(', ')}\nnorm ${p}` });
      return `p = ${p}: ${LI.length} Lipschitz quaternions (Jacobi: 8(p+1) = ${8 * (p + 1)})${hur ? `, ${HI.length} Hurwitz half-integer ones` : ''}\nstereographic projection from (1, 0, 0, 0)`;
    }
    const a = ctx.params.a;
    const h = Math.min(Math.max(12, Math.ceil(v.radius * 0.8)), 90);
    const cx = Math.round(v.target.x), cy = Math.round(v.target.y), cz = Math.round(v.target.z);
    const maxN = a * a + 3 * (Math.max(Math.abs(cx), Math.abs(cy), Math.abs(cz)) + h + 1) ** 2;
    const s = sieveTo(maxN);
    const L = [], LI = [], H = [], HI = [];
    for (let b = cx - h; b <= cx + h; b++) for (let c = cy - h; c <= cy + h; c++) for (let d = cz - h; d <= cz + h; d++) {
      const n = a * a + b * b + c * c + d * d; if (s.isP(n)) { L.push(b, c, d); LI.push(n); }
      if (hur) { const B = b + 0.5, Cc = c + 0.5, D = d + 0.5, A = a + 0.5; const n2 = A * A + B * B + Cc * Cc + D * D; if (s.isP(n2)) { H.push(B, Cc, D); HI.push(n2); } }
    }
    const shell = (n) => hsl((Math.sqrt(n) * 0.05) % 1, 0.7, 0.6);
    const lc = new Float32Array(L.length); for (let i = 0; i < LI.length; i++) lc.set(shell(LI[i]), 3 * i);
    const hc = new Float32Array(H.length); for (let i = 0; i < HI.length; i++) hc.set(C.pink, 3 * i);
    ctx.points('lip', L, lc, { size: 0.55, minPx: 1.5, label: (k) => `q = ${a} + ${L[3 * k]}i + ${L[3 * k + 1]}j + ${L[3 * k + 2]}k\nnorm ${fmt(LI[k])} (prime)` });
    ctx.points('hur', H, hc, { size: 0.45, minPx: 1.5, label: (k) => `q = ${a + 0.5} + ${H[3 * k]}i + ${H[3 * k + 1]}j + ${H[3 * k + 2]}k\nnorm ${fmt(HI[k])} (prime)` });
    return `slice a = ${a}${hur ? ' (Hurwitz points use a + ½)' : ''}, box half-width ${h}\nLipschitz primes ${fmt(LI.length)}, Hurwitz ${fmt(HI.length)}; colour = shell radius`;
  },
};

// ============================================================== zeta landscape
const zetaScene = {
  title: 'Riemann zeta landscape',
  blurb: 'The height is log |ζ(σ + it)|, the colour is the phase arg ζ. The critical line σ = ½ runs along the middle. Zeros are pits that go to −∞ (clipped); the pole at s = 1 is a spike. The white and cyan curves are where Re ζ = 0 and Im ζ = 0: two separate curves on the same surface, and every zero is a place where they cross.',
  params: [
    { id: 't0', label: 'Start at height t', min: 0, max: 3.7, step: 0.01, log: true, value: 1, fmt: fmt, camera: true },
    { id: 'res', label: 'Grid resolution', min: 60, max: 320, step: 10, value: 180 },
    { id: 'hs', label: 'Height scale', min: 0.2, max: 3, step: 0.1, value: 1.2 },
  ],
  layers: [
    { id: 'surf', label: 'log |ζ| surface, coloured by phase', color: '#7f6bff' },
    { id: 're', label: 'Re ζ = 0 curve', color: '#ffffff' },
    { id: 'im', label: 'Im ζ = 0 curve', color: '#3ad7ff' },
    { id: 'zeros', label: 'Zeros on the critical line (Hardy Z sign changes)', color: '#ffd27a' },
    { id: 'crit', label: 'Critical line σ = ½ and the strip edges', color: '#ff6fae' },
  ],
  findings: [
    'Every zero found here lies on σ = ½, as the Riemann hypothesis says; it has been checked for the first 10¹³ zeros (Gourdon 2004) and beyond 3·10¹² rigorously (Platt and Trudgian 2021).',
    'The Im ζ = 0 curves come in from σ = +∞ almost horizontally and cross the critical line between zeros: these are the "Gram points" that make zeros countable.',
    'Zoom in and the grid is recomputed at the same resolution over the smaller window, so pits resolve into exact crossings instead of blurring.',
  ],
  camera: (p) => ({ pos: [-22, 18, p.t0 + 16], target: [0, 0, p.t0 + 22] }),
  build(ctx, v) {
    const { THREE } = ctx; const SX = 4, hs = ctx.params.hs, res = ctx.params.res;
    ['surf', 're', 'im', 'zeros', 'crit'].forEach(ctx.clear);
    const span = Math.max(1, Math.min(v.radius * 1.2, 80));
    let tA = v.target.z - span, tB = v.target.z + span;
    tA = Math.max(0, tA); if (tB - tA < 2) tB = tA + 2;
    const sA = Math.max(-3, 0.5 + (v.target.x - span) / SX), sB = Math.min(4, 0.5 + (v.target.x + span) / SX);
    const nx = Math.max(20, Math.round(res * Math.min(1, (sB - sA) / 2.5))), nz = res;
    const Z = new Float64Array((nx + 1) * (nz + 1) * 2);
    const pos = new Float32Array((nx + 1) * (nz + 1) * 3), col = new Float32Array((nx + 1) * (nz + 1) * 3);
    const H = (re, im) => { const m = Math.hypot(re, im); return Math.max(-6, Math.min(4, Math.log(m + 1e-300))) * hs; };
    for (let j = 0; j <= nz; j++) for (let i = 0; i <= nx; i++) {
      const s = sA + (sB - sA) * i / nx, t = tA + (tB - tA) * j / nz, k = j * (nx + 1) + i;
      let [re, im] = Math.abs(s - 1) < 1e-9 && t < 1e-9 ? [1e6, 0] : M.zeta(s, t);
      Z[2 * k] = re; Z[2 * k + 1] = im;
      pos.set([(s - 0.5) * SX, H(re, im), t], 3 * k);
      const ph = (Math.atan2(im, re) / (2 * Math.PI) + 1) % 1; col.set(hsl(ph, 0.75, 0.5), 3 * k);
    }
    const idx = []; for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) { const a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1, d = c + 1; idx.push(a, c, b, b, c, d); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setIndex(idx); g.computeVertexNormals();
    ctx.mesh('surf', g, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.65, metalness: 0.05, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }), 0);
    // marching squares on Re and Im
    for (const [layer, comp, color] of [['re', 0, 0xffffff], ['im', 1, 0x3ad7ff]]) {
      const seg = [];
      const P = (k) => [pos[3 * k], pos[3 * k + 1] + 0.03, pos[3 * k + 2]];
      const lerp = (k1, k2) => { const a = Z[2 * k1 + comp], b = Z[2 * k2 + comp], f = a / (a - b); const p1 = P(k1), p2 = P(k2); return [p1[0] + f * (p2[0] - p1[0]), p1[1] + f * (p2[1] - p1[1]), p1[2] + f * (p2[2] - p1[2])]; };
      for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
        const k = [j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i];
        const pts = [];
        for (let e = 0; e < 4; e++) { const k1 = k[e], k2 = k[(e + 1) % 4]; if ((Z[2 * k1 + comp] > 0) !== (Z[2 * k2 + comp] > 0)) pts.push(lerp(k1, k2)); }
        if (pts.length >= 2) seg.push(...pts[0], ...pts[1]); if (pts.length === 4) seg.push(...pts[2], ...pts[3]);
      }
      ctx.lines(layer, seg, color, { segments: true, order: 2 });
    }
    // zeros on the critical line
    const zs = M.zetaZeros(Math.max(tA, 1), tB, Math.min(0.05, 2 * Math.PI / Math.log(Math.max(tB, 10)) / 20));
    const zp = []; for (const t of zs) zp.push(0, -6 * hs, t);
    ctx.points('zeros', zp, new Float32Array(zp.length).map((_, i) => C.prime[i % 3]), { size: 0.35, minPx: 4, label: (k) => `zero ρ = ½ + ${zs[k].toFixed(9)} i` });
    const zl = []; for (const t of zs) zl.push(0, -6 * hs, t, 0, 1 * hs, t);
    ctx.lines('zeros', zl, 0xffd27a, { segments: true, opacity: 0.5 });
    ctx.lines('crit', [0, 0.05, tA, 0, 0.05, tB, -0.5 * SX, 0.05, tA, -0.5 * SX, 0.05, tB, 0.5 * SX, 0.05, tA, 0.5 * SX, 0.05, tB], 0xff6fae, { segments: true, opacity: 0.8, order: 3 });
    return `σ from ${sA.toFixed(2)} to ${sB.toFixed(2)}, t from ${tA.toFixed(2)} to ${tB.toFixed(2)}\ngrid ${nx}×${nz} = ${fmt((nx + 1) * (nz + 1))} evaluations of ζ (Euler–Maclaurin)\n${zs.length} zeros found on the critical line in this window`;
  },
};

// ============================================================== gap phase space
const gaps = {
  title: 'Prime gap phase space',
  blurb: 'Takens delay embedding: every run of three consecutive prime gaps (g₁, g₂, g₃) becomes one point in 3D. If prime gaps came from a low-dimensional dynamical system they would trace a thin curve or surface here. Each cell is one triple of even gaps, sized by how often it occurs and coloured by how much more (red) or less (blue) often it occurs than if consecutive gaps were independent (log ratio; rare triples stay white). Because the forbidden cells are missing, most allowed cells come out red.',
  params: [
    { id: 'x0', label: 'Window starts at', min: 3, max: 13, step: 0.1, log: true, value: 1e9, fmt: log10fmt },
    { id: 'W', label: 'Window length', min: 5, max: 7.5, step: 0.1, log: true, value: 2e7, fmt: log10fmt },
    { id: 'gmax', label: 'Largest gap shown', min: 20, max: 120, step: 2, value: 60, camera: true },
  ],
  layers: [
    { id: 'cells', label: 'Gap triples: size = frequency, colour = excess over shuffled', color: '#ffd27a' },
    { id: 'shuf', label: 'Shuffled gaps (same histogram, order destroyed)', color: '#4f9dff', on: false },
    { id: 'box', label: 'Axes', color: '#59606f' },
  ],
  findings: [
    'The cloud fills the whole positive octant with a smooth exponential falloff: no curve, no surface, no attractor. Correlation dimension, TwoNN dimension and persistent homology all match shuffled gaps (results M1, M3, M4).',
    'There is one exact fold. Two consecutive gaps that are both ≡ 2 (mod 6), or both ≡ 4, never occur after (3, 5, 7): one of the three primes would be divisible by 3. So the cloud lives on a sub-lattice and whole families of cells that an independent-gap model expects stay empty: look for the missing cells where g₁ = g₂ = 2, 4, 8, 10, …',
    'Measured at 10⁹: gap pairs ≡ (2, 4) or (4, 2) mod 6 occur 2.74 times as often as independent gaps would give, pairs ≡ (0, 0) 0.98 times, and a repeated gap 0.84 times. This is the mod-6 structure behind the last-digit bias of Lemke Oliver and Soundararajan (2016): arithmetic, not geometry.',
    'Next-gap prediction from the previous gaps reaches only a small correlation, and almost all of it comes from that mod-6 rule (result M2).',
  ],
  camera: (p) => ({ pos: [p.gmax * 1.4, p.gmax * 1.1, p.gmax * 1.6], target: [p.gmax * 0.25, p.gmax * 0.25, p.gmax * 0.25] }),
  static: true,
  build(ctx) {
    const x0 = ctx.params.x0, W = Math.min(ctx.params.W, 3e7), gm = ctx.params.gmax;
    ['cells', 'shuf', 'box'].forEach(ctx.clear);
    const ps = M.primesInWindow(x0, x0 + W); const g = []; for (let i = 1; i < ps.length; i++) g.push(ps[i] - ps[i - 1]);
    const n = g.length - 2;
    const count = (arr) => { const mp = new Map(); for (let i = 0; i + 2 < arr.length; i++) { if (arr[i] > gm || arr[i + 1] > gm || arr[i + 2] > gm) continue; const k = arr[i] * 1e6 + arr[i + 1] * 1e3 + arr[i + 2]; mp.set(k, (mp.get(k) || 0) + 1); } return mp; };
    const obs = count(g);
    const shuf = M.shuffle(g, M.mulberry32(7)); const sh = count(shuf);
    // expectation under independence (product of marginals)
    const f = new Map(); for (const x of g) f.set(x, (f.get(x) || 0) + 1);
    const P = [], Cc = [], L = [], S = [], SC = [], SL = [];
    let maxc = 0; for (const c of obs.values()) maxc = Math.max(maxc, c);
    const sz = (c) => 2 * Math.cbrt(c / maxc) + 0.15;
    for (const [k, c] of obs) {
      const a = Math.floor(k / 1e6), b = Math.floor(k / 1e3) % 1e3, d = k % 1e3;
      const e = n * (f.get(a) / g.length) * (f.get(b) / g.length) * (f.get(d) / g.length);
      const z = (c - e) / Math.sqrt(e);
      P.push(a, b, d); Cc.push(...diverging(e >= 3 ? 3 * Math.log2(c / e) : 0)); void z; L.push(`gaps (${a}, ${b}, ${d}): ${fmt(c)} times\nshuffled expectation ${e.toFixed(1)}  (${(c / e).toFixed(2)}×)`);
    }
    for (const [k, c] of sh) { const a = Math.floor(k / 1e6), b = Math.floor(k / 1e3) % 1e3, d = k % 1e3; S.push(a + gm * 1.3, b, d); SC.push(...C.blue); SL.push(`shuffled (${a}, ${b}, ${d}): ${fmt(c)}`); }
    // one Points object per size class keeps sizes honest
    const bySize = (PP, CC, LL, layer, keyCount) => {
      const groups = new Map();
      for (let i = 0; i < PP.length / 3; i++) { const s = Math.round(sz(keyCount(i)) * 8) / 8; if (!groups.has(s)) groups.set(s, []); groups.get(s).push(i); }
      for (const [s, ids] of groups) {
        const pp = new Float32Array(ids.length * 3), cc = new Float32Array(ids.length * 3);
        ids.forEach((i, j) => { pp.set(PP.slice(3 * i, 3 * i + 3), 3 * j); cc.set(CC.slice(3 * i, 3 * i + 3), 3 * j); });
        ctx.points(layer, pp, cc, { size: s, minPx: 2, label: (j) => LL[ids[j]] });
      }
    };
    const oc = [...obs.values()], scs = [...sh.values()];
    bySize(P, Cc, L, 'cells', (i) => oc[i]);
    bySize(S, SC, SL, 'shuf', (i) => scs[i]);
    ctx.lines('box', [0, 0, 0, gm, 0, 0, 0, 0, 0, 0, gm, 0, 0, 0, 0, 0, 0, gm, 0, 0, 0, gm, gm, gm], 0x59606f, { segments: true, opacity: 0.6 });
    let same = 0; for (let i = 0; i + 1 < g.length; i++) if (g[i] === g[i + 1]) same++;
    let sameS = 0; for (let i = 0; i + 1 < shuf.length; i++) if (shuf[i] === shuf[i + 1]) sameS++;
    return `${fmt(ps.length)} primes in [${fmt(x0)}, ${fmt(x0 + W)}], ${fmt(obs.size)} distinct triples\nrepeated gap g₁ = g₂: ${(same / (g.length - 1) * 100).toFixed(2)}% vs ${(sameS / (g.length - 1) * 100).toFixed(2)}% shuffled`;
  },
};

// ============================================================== Chebyshev races
const race = {
  title: 'Chebyshev races in 3D',
  blurb: 'Three prime races at once, as one path: x = #{p ≡ 3 mod 4} − #{p ≡ 1 mod 4}, y = #{p ≡ 2 mod 3} − #{p ≡ 1 mod 3}, z = #{p ≡ ±2 mod 5} − #{p ≡ ±1 mod 5}, counted over all primes up to X. Each race is fair in the limit, yet the path drifts into the positive octant: Chebyshev\'s bias toward non-squares.',
  params: [
    { id: 'X', label: 'Primes up to X', min: 4, max: 8, step: 0.1, log: true, value: 1e7, fmt: log10fmt, camera: true },
    { id: 'norm', label: 'Scale by ln x / √x (Rubinstein–Sarnak)', type: 'check', value: false, camera: true },
  ],
  layers: [
    { id: 'path', label: 'Race path, coloured from first prime (red) to last (violet)', color: '#ff6fae' },
    { id: 'ax', label: 'Axes (the lines where a race is tied)', color: '#59606f' },
  ],
  findings: [
    'The path spends most of its time with x, y, z > 0: non-residues lead. Rubinstein and Sarnak (1994) showed, assuming GRH and linear independence of zeta zeros, that the mod-4 race favours 3 about 99.59% of the time in logarithmic density.',
    'The path does cross the planes: the mod-4 race first flips at 26,861, the mod-3 race at 608,981,813,029 (so it never flips in this view).',
    'With the scaling switched on, the path becomes a bounded random-looking curve whose drift away from the origin is the bias itself. Zoom into any stretch and it is recomputed at full resolution.',
  ],
  camera: (p) => { const s = p.norm ? 4 : Math.sqrt(p.X) / Math.log(p.X) * 1.5; return { pos: [s * 2.2, s * 1.6, s * 2.6], target: [s * 0.4, s * 0.4, s * 0.4] }; },
  build(ctx, v) {
    const X = ctx.params.X, norm = ctx.params.norm;
    ['path', 'ax'].forEach(ctx.clear);
    if (!cache.race || cache.race.X !== X) {
      const s = sieveTo(X); const n = Math.round(X / Math.log(X) * 1.2) + 100;
      const xs = new Float64Array(n), a = new Int32Array(n), b = new Int32Array(n), c = new Int32Array(n); let k = 0, A = 0, B = 0, Cc = 0;
      for (let p = 2; p <= X; p++) if (s.isP(p)) { if (p > 2) A += p % 4 === 3 ? 1 : -1; if (p !== 3) B += p % 3 === 2 ? 1 : -1; const r = p % 5; if (p !== 5) Cc += r === 2 || r === 3 ? 1 : -1; xs[k] = p; a[k] = A; b[k] = B; c[k] = Cc; k++; }
      cache.race = { X, k, xs, a, b, c };
    }
    const R = cache.race;
    const sc = (i) => (norm ? Math.log(R.xs[i]) / Math.sqrt(R.xs[i]) : 1);
    const ext = norm ? 6 : Math.sqrt(X) / Math.log(X) * 2;
    ctx.lines('ax', [-ext, 0, 0, ext, 0, 0, 0, -ext, 0, 0, ext, 0, 0, 0, -ext, 0, 0, ext], 0x59606f, { segments: true, opacity: 0.6 });
    // level of detail: keep points inside the view box, then decimate to the budget
    const t = v.target, r = v.radius * 1.3; const inside = [];
    for (let i = 0; i < R.k; i++) { const s = sc(i); const x = R.a[i] * s, y = R.b[i] * s, z = R.c[i] * s; if (Math.abs(x - t.x) < r && Math.abs(y - t.y) < r && Math.abs(z - t.z) < r) inside.push(i); }
    const step = Math.max(1, Math.ceil(inside.length / 400_000));
    const pos = [], col = [];
    let prev = -2;
    const L = Math.log(X);
    for (let j = 0; j < inside.length; j += step) {
      const i = inside[j]; if (i !== prev + step && pos.length) { /* break in path: duplicate to keep a line strip readable */ }
      const s = sc(i); pos.push(R.a[i] * s, R.b[i] * s, R.c[i] * s); col.push(...hsl(0.78 * i / R.k, 0.85, 0.6)); prev = i;
    }
    ctx.lines('path', pos, col, {});
    let pos3 = 0; for (let i = 0; i < R.k; i++) if (R.a[i] > 0 && R.b[i] > 0 && R.c[i] > 0) pos3++;
    return `${fmt(R.k)} primes up to ${fmt(X)}\n${fmt(inside.length)} steps in view, drawing every ${step}${step > 1 ? ' (zoom in for full resolution)' : ' (full resolution)'}\nall three races led by non-residues ${(pos3 / R.k * 100).toFixed(1)}% of the time`;
  },
};


// ============================================================== CRT torus in k dimensions (roadmap E7)
// n mod m with m = p1·p2·…·pk is the same as the k residues (n mod p1, …, n mod pk) (CRT), so the
// classes sit on a k-dimensional torus: one circle per prime. Each circle is placed in its own plane of
// R^(2k); a fixed rotation family R(φ) mixes the planes and the first three coordinates are drawn.
export function crtCoords(r, ps, phi) {
  const k = ps.length, v = new Float64Array(2 * k);
  for (let i = 0; i < k; i++) { const a = 2 * Math.PI * (r % ps[i]) / ps[i]; v[2 * i] = Math.cos(a); v[2 * i + 1] = Math.sin(a); }
  // projection rows: orthonormal 3 x 2k, rotated by phi (Givens rotations between consecutive planes)
  const out = [0, 0, 0];
  for (let i = 0; i < k; i++) {
    const w = 1 + i * 0.35, ang = phi * (i + 1) + i * 2.399963; // golden angle spreads the planes
    const ca = Math.cos(ang), sa = Math.sin(ang), x = v[2 * i], y = v[2 * i + 1];
    out[0] += w * (ca * x - sa * y);
    out[1] += w * (sa * x + ca * y) * Math.cos(ang * 0.5);
    out[2] += w * (sa * x + ca * y) * Math.sin(ang * 0.5) + w * 0.5 * Math.sin(2 * Math.PI * i / k) * x;
  }
  return out;
}
const crt = {
  title: 'CRT torus in k dimensions',
  blurb: 'By the Chinese remainder theorem a residue n mod 2·3·5·7·11 is the same as its five remainders mod 2, 3, 5, 7 and 11, so the residue classes are the points of a five-dimensional torus, one circle per prime. Each class is drawn at its place on that torus, projected to 3D. Turn the projection to see the circles. Classes that share a factor with m can hold at most one prime; the others share the primes almost equally.',
  params: [
    { id: 'ps', label: 'Primes of the torus', type: 'select', value: '2,3,5,7,11', camera: true, options: [['2,3,5', '2 · 3 · 5 = 30 (3 circles)'], ['2,3,5,7', '2 · 3 · 5 · 7 = 210 (4 circles)'], ['3,5,7,11', '3 · 5 · 7 · 11 = 1,155 (4 circles)'], ['2,3,5,7,11', '2 · … · 11 = 2,310 (5 circles)'], ['2,3,5,7,11,13', '2 · … · 13 = 30,030 (6 circles)']] },
    { id: 'phi', label: 'Projection angle', min: 0, max: 6.283, step: 0.01, value: 0.6 },
    { id: 'X', label: 'Primes up to X', min: 4, max: 8, step: 0.1, log: true, value: 10_000_000, fmt: log10fmt },
    { id: 'mode', label: 'Colour', type: 'select', value: 'bias', options: [['bias', 'Race: excess over the class average'], ['circle', 'Remainder mod the last prime'], ['sq', 'Square or non-square class']] },
  ],
  layers: [
    { id: 'units', label: 'Classes coprime to m (hold the primes)', color: '#ffd27a' },
    { id: 'non', label: 'Classes sharing a factor with m', color: '#ff5a5a', on: false },
    { id: 'walk', label: 'Path of the first primes', color: '#ff6fae', on: false },
  ],
  findings: [
    'The torus is a product of circles, one per prime. A class holds primes only if it avoids 0 on every circle, so exactly φ(m) of the m points do: 480 of 2,310 for five circles. That is the whole "geometry" of where primes can be, and it is exact.',
    'Seen in 3D the coprime classes form a cloud with the symmetry of the product of circles; turning the projection shows each circle in turn. No class is preferred beyond Chebyshev\'s small lead for non-squares (colour "Race").',
    'Adding a circle (a new prime p) multiplies the classes by p and the coprime ones by p − 1: the share of classes that can hold primes falls like the product of (1 − 1/p), which is why primes thin out (Mertens).',
  ],
  camera: () => ({ pos: [25, 35, 85] }),
  static: false,
  build(ctx) {
    const ps = ctx.params.ps.split(',').map(Number), m = ps.reduce((a, b) => a * b, 1), X = ctx.params.X, phi = ctx.params.phi;
    ['units', 'non', 'walk'].forEach(ctx.clear);
    const s = sieveTo(X), cnt = new Float64Array(m), order = [];
    for (let n = 2; n <= X; n++) if (s.isP(n)) { cnt[n % m]++; if (order.length < 300) order.push(n); }
    let units = 0, sum = 0; for (let r = 0; r < m; r++) if (M.gcd(r, m) === 1) { units++; sum += cnt[r]; }
    let ss = 0; for (let r = 0; r < m; r++) if (M.gcd(r, m) === 1) ss += (cnt[r] - sum / units) ** 2;
    const mean = sum / units, sd = Math.sqrt(ss / units) || 1, sq = new Set(); for (let r = 0; r < m; r++) if (M.gcd(r, m) === 1) sq.add((r * r) % m);
    const scale = 10 / Math.sqrt(ps.length), U = [], UC = [], UL = [], N = [], NC = [], NL = [];
    const last = ps[ps.length - 1];
    for (let r = 0; r < m; r++) {
      const c = crtCoords(r, ps, phi).map((x) => x * scale);
      const rem = ps.map((p) => r % p).join(', ');
      if (M.gcd(r, m) !== 1) { N.push(...c); NC.push(...(cnt[r] ? C.orange : C.red)); NL.push(`class ${r} mod ${m} = (${rem})\nshares a factor with ${m}: ${cnt[r]} prime${cnt[r] === 1 ? '' : 's'}`); continue; }
      const z = (cnt[r] - mean) / sd;
      const col = ctx.params.mode === 'bias' ? diverging(z * 1.5) : ctx.params.mode === 'sq' ? (sq.has(r) ? C.blue : C.orange) : hsl((r % last) / last, 0.75, 0.6);
      U.push(...c); UC.push(...col);
      UL.push(`class ${r} mod ${m} = (${rem})\n${fmt(cnt[r])} primes ≤ ${fmt(X)} (average ${mean.toFixed(1)})${sq.has(r) ? '\nsquare class' : '\nnon-square class'}`);
    }
    const sz = Math.max(0.12, 1.4 / Math.cbrt(m));
    ctx.points('units', U, UC, { size: sz, minPx: 3, label: (k) => UL[k] });
    ctx.points('non', N, NC, { size: sz * 0.6, minPx: 2, label: (k) => NL[k] });
    if (ctx.layers.walk.visible) { const W = []; for (const p of order) W.push(...crtCoords(p % m, ps, phi).map((x) => x * scale)); ctx.lines('walk', W, 0xff6fae, { opacity: 0.6 }); }
    return `${units} of ${m} classes are coprime to ${m} (${(100 * units / m).toFixed(1)}%)\n${fmt(sum)} primes ≤ ${fmt(X)}; per class spread ${(Math.sqrt(ss / units) / mean * 100).toFixed(3)}% of the mean`;
  },
};

// ============================================================== covering-map sheets (roadmap E6)
// Polar layout: n at angle n (radians) and radius √n. The map w = z^(1/k) needs the unwrapped angle, so
// it has k sheets: sheet b = floor(n / 2π) mod k, and w sits at angle n / k. Stacking the sheets shows how
// the spiral arms of the polar plot split between them.
export function coverPoint(n, k, mode) {
  if (mode === 'log') { const th = n % (2 * Math.PI); return [Math.log(n) * 6 * Math.cos(th), Math.log(n) * 6 * Math.sin(th), n / (2 * Math.PI) * 0.02]; }
  const a = k === 1 ? n : n / k, r = Math.pow(n, 0.5 / (mode === 'root' ? k : 1)) ;
  return [r * Math.cos(a), r * Math.sin(a), Math.floor(n / (2 * Math.PI)) % k];
}
const cover = {
  title: 'Covering-map sheets',
  blurb: 'Primes in the polar layout (angle n radians, radius √n) have spiral arms. The root map w = z^(1/k) cannot be drawn on one plane: going once round the origin moves you to the next of k sheets. Here the k sheets are stacked. The question is whether primes prefer a sheet, or whether every arm on every sheet is explained by a residue class.',
  params: [
    { id: 'k', label: 'Number of sheets k', min: 1, max: 8, step: 1, value: 3, camera: true },
    { id: 'mode', label: 'Map', type: 'select', value: 'root', options: [['root', 'w = z^(1/k): k sheets'], ['plain', 'polar layout, sheets by turn count'], ['log', 'w = log z (the universal cover, drawn as a helix)']] },
    { id: 'X', label: 'Primes up to X', min: 4, max: 6.5, step: 0.1, log: true, value: 200_000, fmt: log10fmt, camera: true },
    { id: 'gap', label: 'Sheet gap', min: 0, max: 200, step: 1, value: 60 },
  ],
  layers: [
    { id: 'p', label: 'Primes, coloured by sheet', color: '#ffd27a' },
    { id: 'all', label: 'All integers (faint)', color: '#59606f', on: false },
  ],
  findings: [
    'Sheet b holds the n with floor(n/2π) ≡ b (mod k). For k = 2, 4, 5 and 7 the prime counts per sheet agree within the random spread (primes to 10⁷, χ² p from 0.59 to 0.99).',
    'For k = 3 one sheet is short by 0.57% (χ² p = 0.005 at 10⁷), and k = 6 repeats it. This is a residue effect: 2130/113 is within 1.6·10⁻⁶ of 6π (from 710/113 ≈ 2π), so below about 10⁸ the sheet of n is fixed by n mod 2130 = 2·3·5·71. The integers coprime to 2130 give the same shares (1.0022, 0.9941, 1.0037 against the primes\' 1.0025, 0.9943, 1.0032). The bias fades as n·(1/6π − 113/2130) drifts.',
    'The arms are residue effects. In the polar plot an arm is a class n ≡ c (mod q) where q/j approximates 2π (44/7, 710/113). On sheet k the angle is n/k, so arms follow classes mod q where q approximates 2πk; the arms that hold primes are exactly the classes with gcd(c, q) = 1.',
    'The covering map changes how the arms are drawn, not where primes are: the folding seen in 2D layouts is an approximation of 2π by fractions plus Dirichlet\'s theorem for the denominator. That was the expected outcome and it holds.',
  ],
  camera: (p) => { const r = p.mode === 'root' ? Math.pow(p.X, 0.5 / p.k) : Math.sqrt(p.X); return { pos: [0, -r * 2.2, r * 1.4], target: [0, 0, 0], up: [0, 0, 1] }; },
  static: true,
  build(ctx) {
    const k = Math.round(ctx.params.k), X = ctx.params.X, mode = ctx.params.mode;
    ['p', 'all'].forEach(ctx.clear);
    const s = sieveTo(X), P = [], PC = [], PL = [], A = [], AC = [], per = new Float64Array(k);
    const rmax = mode === 'root' ? Math.pow(X, 0.5 / k) : mode === 'log' ? Math.log(X) * 6 : Math.sqrt(X);
    const gap = ctx.params.gap * rmax / 300;
    const lift = (q) => mode === 'log' ? [q[0], q[1], q[2] * rmax / (X / (2 * Math.PI) * 0.02) * 2] : [q[0], q[1], q[2] * gap];
    for (let n = 2; n <= X; n++) {
      const q = coverPoint(n, k, mode);
      if (s.isP(n)) { const b = Math.floor(n / (2 * Math.PI)) % k; per[b]++; P.push(...lift(q)); PC.push(...hsl(b / k, 0.8, 0.6)); PL.push(`${fmt(n)} is prime\nsheet ${b + 1} of ${k}`); }
      else if (ctx.layers.all.visible && n < 400000) { A.push(...lift(q)); AC.push(...C.grey); }
    }
    ctx.points('p', P, PC, { size: rmax / 250, minPx: 1.5, label: (i) => PL[i] });
    if (A.length) ctx.points('all', A, AC, { size: rmax / 400, minPx: 1 });
    const tot = per.reduce((a, b) => a + b, 0), exp = tot / k; let chi = 0; for (const c of per) chi += (c - exp) ** 2 / exp;
    return `${fmt(tot)} primes on ${k} sheet${k > 1 ? 's' : ''}: ${Array.from(per).map(fmt).join(' / ')}\nχ² over sheets = ${chi.toFixed(1)} on ${k - 1} degrees of freedom`;
  },
};

export const SCENES = { helix, 'ulam-cube': ulamCube, sacks, torus, crt, cover, gaussian: gauss, quaternion: quat, zeta: zetaScene, gaps, race };
export const ORDER = ['helix', 'ulam-cube', 'sacks', 'torus', 'crt', 'cover', 'gaussian', 'quaternion', 'zeta', 'gaps', 'race'];
