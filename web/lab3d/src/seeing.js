// N Prime 3D lab: interactive versions of the "Seeing primes" pictures (nprime/creative.py).
// Same viewer as the 3D lab: every build(ctx, view) recomputes only what the camera sees, so zooming
// resolves exact numbers instead of enlarging pixels. Flat pictures lie on the ground plane (x, z) with
// the camera looking down; tilt the camera (drag, or the elevation slider) to see them in 3D.
//   2D picture coordinates (u, w)  ->  world (u, height, -w)   (so w points up the screen from above)
import * as M from './math.js';
import { BUDGET, fmt, log10fmt, hsl, hex, sieveTo } from './scenes.js';

// palette of the static pictures (nprime/atlas.py S1..S8), colour-blind checked
const S = {
  blue: hex(0x257de0), orange: hex(0xf47230), green: hex(0x00b894), yellow: hex(0xf2a600), pink: hex(0xee7fac),
  dgreen: hex(0x008a17), violet: hex(0x6a4ce2), red: hex(0xec4647), gold: hex(0xffd27a), pale: hex(0xd6e6f8),
  dark: hex(0x343b4d), grey: hex(0x59606f), mid: hex(0xdfe2e8),
};
const SEE = '/n-prime/seeing/';
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// t in [-1, 1]: below / above what chance predicts
function div(t, scheme) {
  t = clamp(t, -1, 1);
  if (scheme === 'gold') return mix([0.16, 0.13, 0.08], S.gold, (t + 1) / 2);
  const [lo, hi] = scheme === 'heat' ? [hex(0x4f9dff), hex(0xff5a5a)] : [S.orange, S.blue];
  return t >= 0 ? mix(S.mid, hi, t) : mix(S.mid, lo, -t);
}
const SCHEME = {
  id: 'scheme', label: 'Colour scheme', type: 'select', value: 'nprime',
  options: [['nprime', 'Blue = more, orange = fewer (as on Seeing primes)'], ['heat', 'Red = more, blue = fewer (as in the 3D lab)'], ['gold', 'Brightness only (dark = fewer, gold = more)']],
};
const schemeWords = (s) => (s === 'heat' ? 'red = more primes than expected, blue = fewer' : s === 'gold' ? 'gold = more primes than expected, dark = fewer' : 'blue = more primes than expected, orange = fewer');

// the part of the ground plane the camera can see, in picture coordinates (u, w)
function groundRect(v, k = 1.15) {
  const r = v.radius * k;
  return { u0: v.target.x - r, u1: v.target.x + r, w0: -v.target.z - r, w1: -v.target.z + r };
}

// flat text label that always faces the camera
function text(ctx, layer, str, x, y, z, h = 1, color = '#c9ccd6') {
  const { THREE } = ctx;
  const c = document.createElement('canvas'), fs = 64, g = c.getContext('2d');
  g.font = `${fs}px system-ui,sans-serif`;
  c.width = Math.ceil(g.measureText(str).width) + 12; c.height = fs + 16;
  g.font = `${fs}px system-ui,sans-serif`; g.fillStyle = color; g.textBaseline = 'middle'; g.fillText(str, 6, c.height / 2);
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
  sp.scale.set(h * c.width / c.height, h, 1); sp.position.set(x, y, z); sp.renderOrder = 5;
  ctx.layers[layer].add(sp); return sp;
}

function colourArray(n, f) { const a = new Float32Array(n * 3); for (let i = 0; i < n; i++) a.set(f(i), 3 * i); return a; }

// ============================================================== 1. prime landscape
const landscape = {
  title: 'Prime landscape',
  back: [SEE + '#1-the-prime-landscape-seen-from-four-angles', 'Seeing primes'],
  blurb: 'The Ulam spiral (1 in the middle, then 2, 3, 4 … spiralling outwards) turned into a landscape. At each spot we count the primes along the two diagonals through it and divide by how many primes random odd numbers of that size would give. Hills = more primes than expected, valleys = fewer, 1 = exactly as expected.',
  params: [
    { id: 'R', label: 'Spiral half-width R', min: 1.3, max: 3.4, step: 0.02, log: true, value: 140, camera: true, fmt: (r) => `${fmt(r)} (numbers to ${log10fmt((2 * r + 1) ** 2)})` },
    { id: 'L', label: 'Diagonal window (numbers averaged)', min: 1, max: 61, step: 2, value: 21, help: 'Longer windows make the diagonal ridges stand out; 1 shows single numbers.' },
    { id: 'blur', label: 'Smoothing passes', min: 0, max: 4, step: 1, value: 1 },
    { id: 'hs', label: 'Height scale', min: 0, max: 3, step: 0.05, value: 1 },
    SCHEME,
  ],
  layers: [
    { id: 'surf', label: 'Landscape: height and colour = primes ÷ expected', color: '#257de0' },
    { id: 'primes', label: 'The primes themselves (when zoomed in)', color: '#ffd27a' },
    { id: 'edge', label: 'Outline of the spiral', color: '#59606f' },
  ],
  findings: [
    'From straight above (elevation 90°) you see long diagonal ridges. Each ridge is a quadratic formula such as n² + n + 41 whose values all lie on one diagonal and happen to be prime unusually often.',
    'Zoom in on a ridge and the landscape is recomputed for that window at one value per number, with the primes drawn as dots: the ridge resolves into the individual primes of that formula.',
    'How tall each ridge stands is predicted by the Bateman–Horn conjecture, which our earlier tests confirmed on 1,005 diagonals. No one has proved that any such formula gives infinitely many primes, so this is a conjecture.',
    'Set the diagonal window to 1 and the ridges dissolve into noise: the pattern lives along diagonals, which is what the averaging is for.',
  ],
  camera: (p) => ({ pos: [p.R * 1.0, p.R * 1.3, p.R * 1.65], target: [0, 0, 0] }),
  build(ctx, v) {
    const { THREE } = ctx; const { R, L, hs, blur, scheme } = ctx.params;
    ['surf', 'primes', 'edge'].forEach(ctx.clear);
    ctx.lines('edge', [-R, 0, -R, R, 0, -R, R, 0, -R, R, 0, R, R, 0, R, -R, 0, R, -R, 0, R, -R, 0, -R], 0x59606f, { segments: true, opacity: 0.6 });
    const g = groundRect(v, 1.1);
    let u0 = Math.max(-R, Math.floor(g.u0)), u1 = Math.min(R, Math.ceil(g.u1)), w0 = Math.max(-R, Math.floor(g.w0)), w1 = Math.min(R, Math.ceil(g.w1));
    if (u1 - u0 < 6 || w1 - w0 < 6) { u0 = -R; u1 = R; w0 = -R; w1 = R; }
    const span = Math.max(u1 - u0, w1 - w0) + 1, RES = 300;
    const c = Math.max(1, Math.ceil(span / RES));
    const nu = Math.ceil((u1 - u0 + 1) / c), nw = Math.ceil((w1 - w0 + 1) / c);
    const pad = c === 1 ? (L - 1) / 2 : 0;
    const s = sieveTo((2 * (R + pad) + 3) ** 2);
    const D = new Float32Array(nu * nw), E = new Float32Array(nu * nw);
    const expOf = (n) => (n % 2 === 1 ? 2 / Math.log(Math.max(n, 3)) : 0); // chance for odd n, 0 for even
    const primesIn = [];
    if (c === 1) {
      const PW = nu + 2 * pad, PH = nw + 2 * pad, ob = new Uint8Array(PW * PH), ex = new Float32Array(PW * PH);
      for (let j = 0; j < PH; j++) for (let i = 0; i < PW; i++) {
        const n = M.ulamN(u0 - pad + i, w0 - pad + j), k = j * PW + i;
        ob[k] = s.isP(n) ? 1 : 0; ex[k] = expOf(n);
        if (ob[k] && i >= pad && j >= pad && i < pad + nu && j < pad + nw) primesIn.push(i - pad, j - pad, n);
      }
      for (let j = 0; j < nw; j++) for (let i = 0; i < nu; i++) {
        let d = 0, e = 0;
        for (let t = -pad; t <= pad; t++) {
          const a = (j + pad + t) * PW + (i + pad + t), b = (j + pad - t) * PW + (i + pad + t);
          d += ob[a] + ob[b]; e += ex[a] + ex[b];
        }
        D[j * nu + i] = d; E[j * nu + i] = e;
      }
    } else {
      for (let y = w0; y <= w1; y++) { const j = Math.floor((y - w0) / c); for (let x = u0; x <= u1; x++) { const n = M.ulamN(x, y), k = j * nu + Math.floor((x - u0) / c); if (s.isP(n)) D[k]++; E[k] += expOf(n); } }
    }
    const box = (A) => { const B = new Float32Array(A.length); for (let j = 0; j < nw; j++) for (let i = 0; i < nu; i++) { let t = 0, q = 0; for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) { const a = i + di, b = j + dj; if (a >= 0 && b >= 0 && a < nu && b < nw) { t += A[b * nu + a]; q++; } } B[j * nu + i] = t / q; } return B; };
    let Dd = D, Ee = E; for (let k = 0; k < blur; k++) { Dd = box(Dd); Ee = box(Ee); }
    const ratio = new Float32Array(nu * nw); for (let k = 0; k < ratio.length; k++) ratio[k] = clamp(Ee[k] > 1e-9 ? Dd[k] / Ee[k] : 1, 0, 3);
    const hu = hs * span * 0.035;
    const pos = new Float32Array(nu * nw * 3), col = new Float32Array(nu * nw * 3);
    for (let j = 0; j < nw; j++) for (let i = 0; i < nu; i++) {
      const k = j * nu + i, x = u0 + (i + 0.5) * c - 0.5, y = w0 + (j + 0.5) * c - 0.5;
      pos.set([x, ratio[k] * hu, -y], 3 * k); col.set(div((ratio[k] - 1) / (ratio[k] > 1 ? 0.9 : 0.6), scheme), 3 * k);
    }
    const idx = []; for (let j = 0; j + 1 < nw; j++) for (let i = 0; i + 1 < nu; i++) { const a = j * nu + i, b = a + 1, cc = a + nu, d = cc + 1; idx.push(a, b, cc, b, d, cc); }
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setAttribute('color', new THREE.BufferAttribute(col, 3)); geo.setIndex(idx); geo.computeVertexNormals();
    ctx.mesh('surf', geo, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }), 0);
    // hover labels for the surface: one invisible-size point per vertex
    const lab = (k) => { const i = k % nu, j = Math.floor(k / nu); const x = u0 + i * c, y = w0 + j * c; return c === 1 ? `n = ${fmt(M.ulamN(x, y))} at (${x}, ${y})\nprimes ÷ expected along its diagonals: ${ratio[k].toFixed(2)}` : `block of ${c}×${c} numbers at (${x}, ${y})\nprimes ÷ expected: ${ratio[k].toFixed(2)}`; };
    ctx.points('surf', pos, col, { size: 0.01, minPx: 0.5, label: lab });
    if (c === 1 && span <= 140) {
      const pp = [], ids = [];
      for (let q = 0; q < primesIn.length; q += 3) { const i = primesIn[q], j = primesIn[q + 1]; pp.push(u0 + i, ratio[j * nu + i] * hu + 0.15, -(w0 + j)); ids.push(primesIn[q + 2]); }
      ctx.points('primes', pp, colourArray(ids.length, () => S.gold), { size: 0.45, minPx: 2.5, order: 2, label: (k) => `n = ${fmt(ids[k])}, prime` });
    }
    const nmax = (2 * Math.max(Math.abs(u0), Math.abs(u1), Math.abs(w0), Math.abs(w1)) + 1) ** 2;
    return (c === 1 ? `one value per number (diagonal window ${L}), ${nu}×${nw} numbers in view` : `zoomed out: blocks of ${c}×${c} numbers (zoom in for one value per number)`) +
      `\nnumbers up to ${fmt(nmax)} in view\n${schemeWords(scheme)}`;
  },
};

// ============================================================== 2. wheel (rows of m)
const wheel = {
  title: 'The wheel: primes in rows of m',
  back: [SEE + '#3-the-wheel-of-210', 'Seeing primes'],
  blurb: 'The numbers 0, 1, 2 … written in rows of m, so each column holds the numbers with the same remainder after dividing by m. Columns whose remainder shares a factor with m can never hold a prime (except that factor itself). Pick m and see which columns survive.',
  params: [
    { id: 'm', label: 'Row length m', type: 'select', value: '210', camera: true, options: [['6', '6 = 2·3'], ['10', '10 (last digit)'], ['12', '12'], ['30', '30 = 2·3·5'], ['60', '60'], ['100', '100'], ['210', '210 = 2·3·5·7'], ['360', '360'], ['2310', '2310 = 2·3·5·7·11']] },
    { id: 'N', label: 'Numbers up to N', min: 2.5, max: 8, step: 0.05, log: true, value: 25200, camera: true, fmt: log10fmt },
    { id: 'col', label: 'Colour primes', type: 'select', value: 'mono', options: [['mono', 'All the same'], ['class', 'One colour per column'], ['twin', 'Twin primes (p and p + 2 both prime) in orange']] },
    { id: 'comp', label: 'Show non-primes when zoomed in', type: 'check', value: true },
  ],
  layers: [
    { id: 'primes', label: 'Primes (or prime density per column when zoomed out)', color: '#ffd27a' },
    { id: 'comp', label: 'Non-primes', color: '#59606f' },
    { id: 'cols', label: 'Columns: allowed (pale blue), blocked (dark)', color: '#d6e6f8' },
  ],
  findings: [
    'Only φ(m) columns can hold primes: 48 of 210, 480 of 2310, 4 of 10. These are the remainders that share no factor with m (Euler\'s totient). This is the "wheel" that fast prime searches use to skip numbers.',
    'The only primes in blocked columns are the prime factors of m themselves, in the first row.',
    'Zoomed out, each allowed column is coloured by how far its prime count sits above or below the average column: the differences are small and wander, which is Dirichlet\'s theorem (equal shares in the long run) plus the prime races.',
  ],
  camera: (p) => { const m = +p.m, rows = Math.ceil(p.N / m), H = Math.min(rows, m * 0.65); return { pos: [m / 2, Math.max(m, H) * 1.05, H / 2 + 0.001], target: [m / 2, 0, H / 2] }; },
  build(ctx, v) {
    const m = +ctx.params.m, N = ctx.params.N, rows = Math.ceil(N / m);
    ['primes', 'comp', 'cols'].forEach(ctx.clear);
    const s = sieveTo(N + 2);
    const allowed = []; for (let c = 0; c < m; c++) allowed.push(M.gcd(c, m) === 1);
    const lp = [], lc = []; for (let c = 0; c < m; c++) { const k = allowed[c] ? S.pale : S.dark; lp.push(c, -0.02, -0.5, c, -0.02, rows - 0.5); lc.push(...k, ...k); }
    ctx.lines('cols', lp, lc, { segments: true, opacity: 0.35 });
    const r = v.radius * 1.15;
    const c0 = clamp(Math.floor(v.target.x - r), 0, m - 1), c1 = clamp(Math.ceil(v.target.x + r), 0, m - 1);
    const r0 = clamp(Math.floor(v.target.z - r), 0, rows - 1), r1 = clamp(Math.ceil(v.target.z + r), 0, rows - 1);
    const cells = (c1 - c0 + 1) * (r1 - r0 + 1);
    const units = []; for (let c = c0; c <= c1; c++) if (allowed[c]) units.push(c);
    const uix = new Map(); allowed.forEach((a, c) => { if (a) uix.set(c, uix.size); });
    if (cells <= 1_200_000) {
      const P = [], PC = [], ids = [], Q = [], qi = [];
      const showC = ctx.params.comp && cells <= 150_000;
      for (let row = r0; row <= r1; row++) for (let c = c0; c <= c1; c++) {
        const n = row * m + c; if (n > N) continue;
        if (s.isP(n)) {
          P.push(c, 0, row); ids.push(n);
          const cl = ctx.params.col === 'class' ? (allowed[c] ? hsl(uix.get(c) / uix.size, 0.75, 0.62) : [1, 1, 1]) : ctx.params.col === 'twin' ? (s.isP(n + 2) || (n > 2 && s.isP(n - 2)) ? S.orange : S.blue) : S.gold;
          PC.push(...cl);
        } else if (showC) { Q.push(c, 0, row); qi.push(n); }
      }
      ctx.points('primes', P, PC, { size: 0.8, minPx: 1.6, label: (k) => `n = ${fmt(ids[k])}, prime\nrow starts at ${fmt(ids[k] - ids[k] % m)}, column ${ids[k] % m}` });
      if (Q.length) ctx.points('comp', Q, colourArray(qi.length, () => S.grey), { size: 0.45, minPx: 1, label: (k) => { const n = qi[k], d = M.gcd(n % m, m); return `n = ${fmt(n)}, not prime\ncolumn ${n % m}${d > 1 ? `: shares the factor ${d} with ${m}` : ''}`; } });
      let bad = 0; for (let k = 0; k < ids.length; k++) if (!allowed[ids[k] % m]) bad++;
      return `exact: rows ${fmt(r0)} to ${fmt(r1)} (numbers ${fmt(r0 * m)} to ${fmt(Math.min(N, r1 * m + m - 1))})\n${fmt(ids.length)} primes in view, ${bad} of them in blocked columns (the prime factors of ${m})\nallowed columns: ${uix.size} of ${m}`;
    }
    const bins = Math.min(500, r1 - r0 + 1), per = (r1 - r0 + 1) / bins;
    const cnt = new Float64Array(m * bins);
    for (let row = r0; row <= r1; row++) { const b = Math.min(bins - 1, Math.floor((row - r0) / per)); for (const c of units) { const n = row * m + c; if (n <= N && s.isP(n)) cnt[c * bins + b]++; } }
    const P = [], PC = [], lab = [];
    for (let b = 0; b < bins; b++) {
      let tot = 0; for (const c of units) tot += cnt[c * bins + b];
      const mean = tot / Math.max(1, units.length);
      for (const c of units) {
        const k = cnt[c * bins + b], z = mean > 0 ? (k - mean) / Math.sqrt(mean) : 0;
        P.push(c, 0, r0 + (b + 0.5) * per); PC.push(...div(z / 3, 'nprime'));
        lab.push(`column ${c}, rows ${fmt(r0 + b * per)}–${fmt(r0 + (b + 1) * per)}\n${fmt(k)} primes (column average ${mean.toFixed(1)})`);
      }
    }
    ctx.points('primes', P, PC, { size: Math.max(0.9, per * 0.9), minPx: 2, label: (k) => lab[k] });
    return `zoomed out: ${bins} bands of ${per.toFixed(0)} rows per allowed column\nblue = more primes than the average column, orange = fewer\nzoom in to see every number`;
  },
};

// ============================================================== 3. Hilbert curve
const hilbert = {
  title: 'Primes along a Hilbert curve',
  back: [SEE + '#4-a-hilbert-curve-when-a-layout-shows-nothing', 'Seeing primes'],
  blurb: 'A Hilbert curve visits every square of a 2ᵏ × 2ᵏ grid without crossing itself, keeping numbers that are close together close on the page. The numbers 1, 2, 3 … are laid along it. Zoom in to see the curve itself and every number on it.',
  params: [
    { id: 'o', label: 'Grid size 2ᵏ × 2ᵏ, k =', min: 3, max: 12, step: 1, value: 9, camera: true, fmt: (k) => `${k} (${fmt(4 ** k)} numbers)` },
    { id: 'col', label: 'Colour primes', type: 'select', value: 'six', options: [['six', 'Blue 6k + 1, orange 6k − 1 (as on Seeing primes)'], ['mono', 'All gold']] },
    { id: 'path', label: 'Draw the curve when zoomed in', type: 'check', value: true },
  ],
  layers: [
    { id: 'primes', label: 'Primes (or prime density per block when zoomed out)', color: '#257de0' },
    { id: 'path', label: 'The Hilbert curve', color: '#59606f' },
  ],
  findings: [
    'Almost no pattern: blue and orange primes look like even static. That is the lesson. The lines in the Ulam spiral appear because a square spiral puts the values of one quadratic formula on a straight line; the Hilbert curve does not, so nothing lines up.',
    'Zoomed out, each square block of the curve holds one unbroken run of numbers (a property of the Hilbert curve), so its colour is an exact count: blocks near the start are bluer because small numbers are more often prime, and the rest are flat, as 1/ln n predicts.',
    'How sure: Layout. The picture tells you about the drawing, not about a hidden 2D structure of the primes.',
  ],
  camera: (p) => { const n = 2 ** p.o; return { pos: [n / 2, n * 1.15, -n / 2 + 0.001], target: [n / 2, 0, -n / 2] }; },
  build(ctx, v) {
    const o = ctx.params.o, n = 2 ** o, N = n * n;
    ['primes', 'path'].forEach(ctx.clear);
    const s = sieveTo(N + 1);
    const g = groundRect(v);
    const x0 = clamp(Math.floor(g.u0), 0, n - 1), x1 = clamp(Math.ceil(g.u1), 0, n - 1), y0 = clamp(Math.floor(g.w0), 0, n - 1), y1 = clamp(Math.ceil(g.w1), 0, n - 1);
    const cells = (x1 - x0 + 1) * (y1 - y0 + 1);
    ctx.lines('path', [-0.5, -0.01, 0.5, n - 0.5, -0.01, 0.5, n - 0.5, -0.01, 0.5, n - 0.5, -0.01, -n + 0.5, n - 0.5, -0.01, -n + 0.5, -0.5, -0.01, -n + 0.5, -0.5, -0.01, -n + 0.5, -0.5, -0.01, 0.5], 0x59606f, { segments: true, opacity: 0.5 });
    if (cells <= 600_000) {
      const P = [], PC = [], ids = []; let a1 = 0, a5 = 0;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const val = M.hilbertXy2d(o, x, y) + 1;
        if (!s.isP(val)) continue;
        P.push(x, 0, -y); ids.push(val);
        const six = val % 6 === 1 ? S.blue : val % 6 === 5 ? S.orange : [1, 1, 1];
        if (val % 6 === 1) a1++; else if (val % 6 === 5) a5++;
        PC.push(...(ctx.params.col === 'six' ? six : S.gold));
      }
      ctx.points('primes', P, PC, { size: 0.8, minPx: 1.4, label: (k) => `n = ${fmt(ids[k])}, prime (${ids[k] % 6 === 1 ? '6k + 1' : ids[k] % 6 === 5 ? '6k − 1' : 'below 5'})\nat (${P[3 * k]}, ${-P[3 * k + 2]})` });
      if (ctx.params.path && cells <= 40_000) {
        const seg = [], sc = [];
        for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
          const d = M.hilbertXy2d(o, x, y); if (d + 1 >= N) continue;
          const [a, b] = M.hilbertD2xy(o, d + 1); seg.push(x, -0.005, -y, a, -0.005, -b);
          const t = d / N, c = hsl(0.6 - 0.6 * t, 0.25, 0.45); sc.push(...c, ...c);
        }
        ctx.lines('path', seg, sc, { segments: true, opacity: 0.85 });
      }
      return `exact: ${fmt(cells)} numbers in view, ${fmt(ids.length)} primes\n6k + 1: ${fmt(a1)}, 6k − 1: ${fmt(a5)}${ctx.params.path && cells > 40_000 ? '\nzoom in further to draw the curve itself' : ''}`;
    }
    let b = 1; while (((x1 - x0 + 1) / b) * ((y1 - y0 + 1) / b) > 160_000) b *= 2;
    const P = [], PC = [], lab = [];
    for (let by = Math.floor(y0 / b); by <= Math.floor(y1 / b); by++) for (let bx = Math.floor(x0 / b); bx <= Math.floor(x1 / b); bx++) {
      const d0 = Math.floor(M.hilbertXy2d(o, bx * b, by * b) / (b * b)) * b * b; // a b×b aligned block = one run of b² numbers
      let cnt = 0; for (let d = d0 + 1; d <= d0 + b * b; d++) if (s.isP(d)) cnt++;
      let e = 0; if (d0 < 4096) { for (let d = Math.max(2, d0 + 1); d <= d0 + b * b; d++) e += 1 / Math.log(d); } else e = b * b / Math.log(d0 + b * b / 2);
      P.push(bx * b + (b - 1) / 2, 0, -(by * b + (b - 1) / 2)); PC.push(...div((cnt - e) / Math.sqrt(Math.max(e, 1)) / 3, 'nprime'));
      lab.push(`numbers ${fmt(d0 + 1)} to ${fmt(d0 + b * b)}\n${fmt(cnt)} primes, ${e.toFixed(1)} expected (1/ln n)`);
    }
    ctx.points('primes', P, PC, { size: b * 0.95, minPx: 2, label: (k) => lab[k] });
    return `zoomed out: blocks of ${b}×${b} = ${fmt(b * b)} consecutive numbers\nblue = more primes than 1/ln n predicts, orange = fewer (in √count units)`;
  },
};

// ============================================================== 4. sunflower
const PHI = (1 + Math.sqrt(5)) / 2;
const sunflower = {
  title: 'Sunflower spiral of the primes',
  back: [SEE + '#5-the-sunflower-spiral', 'Seeing primes'],
  blurb: 'Each whole number n is a seed: it sits at distance √n from the centre, turned n times a fixed angle. With the golden angle (137.508°) you get a sunflower. Change the angle and watch spirals turn into straight spokes.',
  params: [
    { id: 'preset', label: 'Turn per seed', type: 'select', value: 'golden', options: [['golden', 'Golden angle 137.508° (sunflower)'], ['f34', '360° × 13/34 = 137.647° (Fibonacci ratio)'], ['f55', '360° × 21/55 = 137.455°'], ['half', '180° (two spokes)'], ['custom', 'My angle (slider below)']] },
    { id: 'angle', label: 'My angle (degrees)', min: 0, max: 180, step: 0.001, value: 137.508, fmt: (a) => a.toFixed(3) + '°' },
    { id: 'N', label: 'Numbers up to N', min: 2.5, max: 7, step: 0.05, log: true, value: 60000, camera: true, fmt: log10fmt },
    { id: 'arms', label: 'Shade the arms that step by', type: 'select', value: '34', options: [['0', 'No shading'], ['21', '21'], ['34', '34'], ['55', '55'], ['89', '89']] },
  ],
  layers: [
    { id: 'primes', label: 'Primes', color: '#f2a600' },
    { id: 'comp', label: 'Other numbers (light = arm can hold primes, dark = never)', color: '#d6e6f8' },
  ],
  findings: [
    'With the golden angle the seeds form spiral arms in Fibonacci counts (21, 34, 55 …). Along one arm the numbers go up in steps of 34 (or 21, 55 …). Arms made only of even numbers hold no primes, which is why some arms look empty.',
    'Try 13/34 of a turn (a fraction): the spirals straighten into 34 spokes, and exactly the spokes with an even remainder (and the one with remainder 17) are empty. The golden angle is the "most irrational" angle, so it never straightens.',
    'How sure: Proven (the empty arms). The golden ratio decides which arms you see, simple division decides which are empty; the primes do not "know" the golden ratio.',
  ],
  camera: (p) => { const R = Math.sqrt(p.N); return { pos: [0, R * 2.3, 0.001], target: [0, 0, 0] }; },
  build(ctx, v) {
    const { N, preset } = ctx.params, k = +ctx.params.arms;
    const deg = preset === 'golden' ? 360 * (1 - 1 / PHI) : preset === 'f34' ? 360 * 13 / 34 : preset === 'f55' ? 360 * 21 / 55 : preset === 'half' ? 180 : ctx.params.angle;
    const a = deg * Math.PI / 180;
    ['primes', 'comp'].forEach(ctx.clear);
    const s = sieveTo(N + 1);
    const g = groundRect(v);
    const near = Math.hypot(Math.max(0, g.u0, -g.u1), Math.max(0, g.w0, -g.w1));
    const far = Math.max(Math.hypot(g.u0, g.w0), Math.hypot(g.u1, g.w0), Math.hypot(g.u0, g.w1), Math.hypot(g.u1, g.w1));
    const n0 = Math.max(1, Math.floor(near * near)), n1 = Math.min(N, Math.ceil(far * far));
    const inR = (x, y) => x >= g.u0 && x <= g.u1 && y >= g.w0 && y <= g.w1;
    const showComp = n1 - n0 <= 150_000;
    const P = [], ids = [], Q = [], QC = [], qi = [];
    for (let n = n0; n <= n1; n++) {
      const pr = s.isP(n); if (!pr && !showComp) continue;
      const r = Math.sqrt(n), th = (n * a) % (2 * Math.PI), x = r * Math.cos(th), y = r * Math.sin(th);
      if (!inR(x, y)) continue;
      if (pr) { P.push(x, 0, -y); ids.push(n); } else { Q.push(x, -0.01, -y); qi.push(n); QC.push(...(k && M.gcd(n % k, k) !== 1 ? S.dark : k ? S.pale : S.grey)); }
    }
    const sz = 0.75;
    ctx.points('primes', P, colourArray(ids.length, () => S.yellow), { size: sz, minPx: 1.6, label: (j) => `n = ${fmt(ids[j])}, prime${k ? `\non the arm ${ids[j] % k} (mod ${k})` : ''}` });
    if (Q.length) ctx.points('comp', Q, new Float32Array(QC), { size: sz * 0.7, minPx: 1, label: (j) => `n = ${fmt(qi[j])}${k ? `\narm ${qi[j] % k} (mod ${k})${M.gcd(qi[j] % k, k) !== 1 ? `: every number on it shares the factor ${M.gcd(qi[j] % k, k)} with ${k}` : ''}` : ''}` });
    return `turn per seed ${deg.toFixed(4)}°\nnumbers ${fmt(n0)} to ${fmt(n1)} in view, ${fmt(ids.length)} primes${showComp ? '' : '\nzoom in to see the other numbers'}`;
  },
};

// ============================================================== 5. dial
const GAPC = [[2, S.blue, '2 (twin primes)'], [4, S.orange, '4'], [6, S.green, '6'], [12, S.yellow, '8 to 12'], [Infinity, S.pink, '14 or more']];
const gapCol = (gp) => { for (const [lim, c] of GAPC) if (gp <= lim) return c; return S.pink; };
const dial = {
  title: 'Primes on a dial',
  back: [SEE + '#6-primes-on-a-360-dial', 'Seeing primes'],
  blurb: 'Each prime p is drawn at the angle (p mod m) out of m equal steps, and further out the bigger it is (distance √p). With m = 360 this is a dial in degrees: 7 means 7°, 367 means one full turn plus 7°.',
  params: [
    { id: 'm', label: 'Steps in one turn m', type: 'select', value: '360', options: [['360', '360 (degrees)'], ['12', '12 (a clock face)'], ['30', '30'], ['44', '44 (polar-plot arms)'], ['100', '100'], ['210', '210'], ['710', '710 (710/113 ≈ 2π)']] },
    { id: 'N', label: 'Primes up to N', min: 3, max: 7, step: 0.05, log: true, value: 200000, camera: true, fmt: log10fmt },
    { id: 'col', label: 'Colour by', type: 'select', value: 'gap', options: [['gap', 'Distance to the next prime'], ['class', 'Spoke (one colour per direction)'], ['mono', 'Gold']] },
    { id: 'lift', label: 'Lift each prime by the distance to the next prime (3D)', type: 'check', value: false },
  ],
  layers: [
    { id: 'primes', label: 'Primes', color: '#257de0' },
    { id: 'rim', label: 'Directions that are used (rim dots)', color: '#e8ecf3' },
    { id: 'ticks', label: 'Angle labels', color: '#8a93a6' },
  ],
  findings: [
    'Out of m directions, primes only use the φ(m) that share no factor with m: 96 of 360, 4 of 12, 20 of 44. Every other direction belongs to multiples of 2, 3 or 5 (and so on).',
    'The colours are mixed on every spoke: knowing a prime\'s direction tells you almost nothing about how far away the next prime is. Lift the primes into 3D to see the gaps as heights: each spoke grows the same "grass".',
    'With m = 710 the spokes bend into the spiral arms of the famous polar plot, because 710/113 is very close to 2π. That is a property of π, not of the primes.',
  ],
  camera: (p) => { const R = Math.sqrt(p.N); return p.lift ? { pos: [R * 1.4, R * 1.3, R * 1.6] } : { pos: [0, R * 2.6, 0.001], target: [0, 0, 0] }; },
  build(ctx, v) {
    const m = +ctx.params.m, N = ctx.params.N, mode = ctx.params.col, lift = ctx.params.lift;
    ['primes', 'rim', 'ticks'].forEach(ctx.clear);
    const s = sieveTo(N + 400);
    const R = Math.sqrt(N), hsc = lift ? R * 0.012 : 0;
    const g = groundRect(v, 1.3);
    const near = lift ? 0 : Math.hypot(Math.max(0, g.u0, -g.u1), Math.max(0, g.w0, -g.w1));
    const p0 = Math.max(2, Math.floor(near * near));
    const units = []; for (let r = 0; r < m; r++) if (M.gcd(r, m) === 1) units.push(r);
    const uix = new Map(units.map((r, j) => [r, j]));
    const P = [], PC = [], ids = [], gp = [];
    const used = new Set();
    let next = p0; while (next <= N && !s.isP(next)) next++;
    for (let p = next; p <= N;) {
      let q = p + 1; while (!s.isP(q)) q++;
      used.add(p % m);
      const th = 2 * Math.PI * (p % m) / m, r = Math.sqrt(p), x = r * Math.cos(th), y = r * Math.sin(th);
      if (lift || (x >= g.u0 && x <= g.u1 && y >= g.w0 && y <= g.w1)) {
        P.push(x, (q - p) * hsc, -y); ids.push(p); gp.push(q - p);
        PC.push(...(mode === 'gap' ? gapCol(q - p) : mode === 'class' ? (uix.has(p % m) ? hsl(uix.get(p % m) / units.length, 0.75, 0.62) : [1, 1, 1]) : S.gold));
      }
      p = q;
    }
    if (ids.length > BUDGET) { // keep it smooth on small devices: thin evenly, zoom in for every prime
      const st = Math.ceil(ids.length / BUDGET), P2 = [], C2 = [], I2 = [], G2 = [];
      for (let i = 0; i < ids.length; i += st) { P2.push(P[3 * i], P[3 * i + 1], P[3 * i + 2]); C2.push(PC[3 * i], PC[3 * i + 1], PC[3 * i + 2]); I2.push(ids[i]); G2.push(gp[i]); }
      P.length = 0; P.push(...P2); PC.length = 0; PC.push(...C2); ids.length = 0; ids.push(...I2); gp.length = 0; gp.push(...G2);
    }
    ctx.points('primes', P, PC, { size: Math.max(0.35, R / 220), minPx: 1.3, label: (k) => `p = ${fmt(ids[k])}\ndirection ${ids[k] % m} of ${m}${m === 360 ? '°' : ''}\nnext prime is ${gp[k]} away` });
    // rim: every direction primes use (counted over 2..N regardless of the view)
    let all = new Set(); for (let p = 2; p <= Math.min(N, 5e6); p++) if (s.isP(p)) all.add(p % m);
    if (N > 5e6) all = new Set([...all, ...used]);
    const rim = [...all].sort((a, b) => a - b), RR = R * 1.04;
    const rp = []; for (const r of rim) { const th = 2 * Math.PI * r / m; rp.push(RR * Math.cos(th), 0, -RR * Math.sin(th)); }
    ctx.points('rim', rp, colourArray(rim.length, () => [0.91, 0.93, 0.95]), { size: R / 90, minPx: 3, label: (k) => `direction ${rim[k]} of ${m}: used by primes` });
    const step = m === 360 ? 30 : m <= 12 ? 1 : m <= 44 ? (m % 4 === 0 ? m / 4 : m / 6) : m / 10;
    for (let r = 0; r < m; r += step) { const th = 2 * Math.PI * r / m; text(ctx, 'ticks', m === 360 ? `${r}°` : `${Math.round(r)}`, R * 1.13 * Math.cos(th), 0, -R * 1.13 * Math.sin(th), R / 22, '#8a93a6'); }
    const legend = mode === 'gap' ? '\nblue 2, orange 4, green 6, yellow 8–12, pink 14+' : '';
    const extra = rim.filter((r) => M.gcd(r, m) !== 1);
    return `${fmt(ids.length)} primes drawn${ids.length >= BUDGET ? ' (thinned: zoom in for all of them)' : ''}\nprimes use ${rim.length - extra.length} of ${m} directions (φ(${m}) = ${units.length})${extra.length ? `, plus ${extra.length} used only by ${extra.join(', ')} themselves` : ''}${legend}`;
  },
};

// ============================================================== 6. last-digit pairs
const digits = {
  title: 'Last digits of neighbouring primes',
  back: [SEE + '#8-last-digits-do-not-like-to-repeat', 'Seeing primes'],
  blurb: 'Every prime above 5 ends in 1, 3, 7 or 9. For each prime, note its last digit and the last digit of the next prime. Each bar is the share of pairs with that combination. If the next digit were a fair dice roll, every bar would reach the glass plane.',
  static: true,
  params: [
    { id: 'b', label: 'Base (10 = last decimal digit; otherwise remainder mod b)', type: 'select', value: '10', camera: true, options: [['10', '10'], ['3', '3'], ['4', '4'], ['5', '5'], ['6', '6'], ['7', '7'], ['8', '8'], ['12', '12'], ['30', '30']] },
    { id: 'x0', label: 'Start counting at', min: 1, max: 12, step: 0.1, log: true, value: 7, fmt: log10fmt },
    { id: 'W', label: 'How many numbers to scan', min: 4, max: 7.7, step: 0.1, log: true, value: 1e7, fmt: log10fmt },
    { id: 'lag', label: 'Compare with the k-th next prime, k =', min: 1, max: 6, step: 1, value: 1 },
    SCHEME,
  ],
  layers: [
    { id: 'bars', label: 'Bars: share of pairs', color: '#257de0' },
    { id: 'fair', label: 'Fair-dice level (glass plane)', color: '#e8ecf3' },
    { id: 'axes', label: 'Labels', color: '#8a93a6' },
  ],
  findings: [
    'The diagonal (same digit twice) sits well below the glass: a prime ending in 1 is followed by another ending in 1 only about 4.4% of the time near 10⁸, not 6.25%. 9 then 1 is the favourite.',
    'Move the start to 10¹⁰ or 10¹²: the bias shrinks, but very slowly (like 1/ln x). Set k = 2 or more and it fades much faster: the bias is about neighbours.',
    'Found by Lemke Oliver and Soundararajan (2016). The counts are exact; their explanation uses the Hardy–Littlewood conjecture, so the why is a conjecture.',
  ],
  camera: (p) => { const n = M.totient(+p.b); return { pos: [n * 1.5 + 2, n * 1.2 + 3, n * 1.9 + 3], target: [n / 2 - 0.5, 1.2, n / 2 - 0.5] }; },
  build(ctx) {
    const { THREE } = ctx; const b = +ctx.params.b, x0 = ctx.params.x0, W = Math.min(ctx.params.W, 5e7), lag = ctx.params.lag, sch = ctx.params.scheme;
    ['bars', 'fair', 'axes'].forEach(ctx.clear);
    const res = []; for (let r = 0; r < b; r++) if (M.gcd(r, b) === 1) res.push(r);
    const ix = new Map(res.map((r, i) => [r, i])), n = res.length;
    const ps = M.primesInWindow(Math.max(x0, b + 1), Math.max(x0, b + 1) + W);
    const T = new Float64Array(n * n); let tot = 0;
    for (let i = 0; i + lag < ps.length; i++) { const a = ix.get(ps[i] % b), c = ix.get(ps[i + lag] % b); if (a == null || c == null) continue; T[a * n + c]++; tot++; }
    const fair = 1 / (n * n), H = 2; // fair share -> height H
    const tops = [], tc = [], lab = [];
    for (let a = 0; a < n; a++) for (let c = 0; c < n; c++) {
      const sh = T[a * n + c] / tot, h = Math.max(0.01, sh / fair * H), col = div((sh / fair - 1) / 0.35, sch);
      const m = ctx.mesh('bars', new THREE.BoxGeometry(0.7, h, 0.7), new THREE.MeshStandardMaterial({ color: new THREE.Color(...col), roughness: 0.6 }));
      m.position.set(c, h / 2, a);
      tops.push(c, h + 0.02, a); tc.push(...col);
      lab.push(`${b === 10 ? 'ends in' : '≡'} ${res[a]} → ${lag > 1 ? `${lag}th next ` : 'next '}${b === 10 ? 'ends in' : '≡'} ${res[c]}\n${(sh * 100).toFixed(3)}% of pairs (${fmt(T[a * n + c])})\n${(sh / fair).toFixed(3)} × the fair share ${(fair * 100).toFixed(3)}%`);
    }
    ctx.points('bars', tops, new Float32Array(tc), { size: 0.1, minPx: 3, label: (k) => lab[k] });
    const plane = ctx.mesh('fair', new THREE.PlaneGeometry(n, n), new THREE.MeshBasicMaterial({ color: 0xe8ecf3, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }), 3);
    plane.rotation.x = -Math.PI / 2; plane.position.set(n / 2 - 0.5, H, n / 2 - 0.5);
    const hS = n > 8 ? 0.22 : 0.3;
    res.forEach((r, i) => { text(ctx, 'axes', String(r), i, 0.05, n - 0.1, hS, '#c9ccd6'); text(ctx, 'axes', String(r), n - 0.1, 0.05, i, hS, '#c9ccd6'); });
    text(ctx, 'axes', b === 10 ? 'next prime ends in →' : `next prime mod ${b} →`, n / 2 - 0.5, 0.05, n + 0.4, hS, '#8a93a6');
    text(ctx, 'axes', b === 10 ? 'this prime ends in' : `this prime mod ${b}`, n + 0.9, 0.05, n / 2 - 0.5, hS, '#8a93a6');
    let diag = 0; for (let a = 0; a < n; a++) diag += T[a * n + a]; diag /= tot;
    return `${fmt(tot)} pairs of primes between ${fmt(ps[0] || x0)} and ${fmt(ps[ps.length - 1] || x0 + W)}\nsame ${b === 10 ? 'last digit' : 'remainder'} twice: ${(diag * 100).toFixed(2)}% (fair dice: ${(100 / n).toFixed(2)}%)`;
  },
};

// ============================================================== 7. gap shapes at many sizes
const gapCache = new Map();
function scaledGaps(k, W) {
  const key = k + ':' + W; if (gapCache.has(key)) return gapCache.get(key);
  const lo = 10 ** k, ps = M.primesInWindow(lo, lo + Math.min(W, lo));
  const g = new Float64Array(ps.length - 1); for (let i = 1; i < ps.length; i++) g[i - 1] = (ps[i] - ps[i - 1]) / Math.log(ps[i - 1]);
  g.sort(); gapCache.set(key, g); if (gapCache.size > 24) gapCache.delete(gapCache.keys().next().value); return g;
}
function above(g, x) { let lo = 0, hi = g.length; while (lo < hi) { const m = (lo + hi) >> 1; if (g[m] <= x) lo = m + 1; else hi = m; } return 1 - lo / g.length; }
const gapshape = {
  title: 'Prime gaps at every size: one shape',
  back: [SEE + '#12-gaps-between-primes-behave-like-waiting-for-a-bus-that-comes-at-random', 'Seeing primes'],
  blurb: 'For numbers of many sizes, take the gaps between neighbouring primes and divide each by ln p (the average gap there). Each blue ribbon shows the share of gaps longer than x. The orange line is e^(−x), the waiting-time rule for events that happen completely at random.',
  params: [
    { id: 'a', label: 'From numbers near 10^', min: 3, max: 12, step: 1, value: 4, camera: true },
    { id: 'z', label: 'to numbers near 10^', min: 4, max: 14, step: 1, value: 10, camera: true },
    { id: 'W', label: 'Numbers scanned at each size', min: 4, max: 7, step: 0.1, log: true, value: 2e6, fmt: log10fmt },
    { id: 'ylog', label: 'Log scale for the share (e^(−x) becomes a straight line)', type: 'check', value: false, camera: true },
  ],
  layers: [
    { id: 'rib', label: 'Share of gaps longer than x, one ribbon per size', color: '#257de0' },
    { id: 'ref', label: 'e^(−x): purely random waiting times', color: '#f47230' },
    { id: 'axes', label: 'Labels', color: '#8a93a6' },
  ],
  findings: [
    'Every ribbon has nearly the same shape, close to the random-waiting curve: about 11 to 12% of gaps are more than twice the average, against 13.5% for pure chance.',
    'Switch on the log scale: e^(−x) becomes a straight line and the primes follow it closely. The small steps come from gaps always being even numbers, and they shrink as the numbers grow.',
    'Zoom into any part of a ribbon: it is resampled over just that range, so the steps resolve exactly.',
    'How sure: Conjecture. Cramér\'s random model (1936) and Gallagher\'s theorem (1976) predict this shape; Gallagher\'s result assumes the Hardy–Littlewood conjecture.',
  ],
  camera: (p) => { const n = Math.max(1, Math.abs(p.z - p.a) + 1), zm = (n - 1) * 2, X = (p.ylog ? 8 : 5) * 10; return { pos: [X * 1.25, 26, zm + X], target: [X * 0.45, 3, zm * 0.5] }; },
  build(ctx, v) {
    const { THREE } = ctx; const a = Math.min(ctx.params.a, ctx.params.z), z = Math.max(ctx.params.a, ctx.params.z), W = ctx.params.W, ylog = ctx.params.ylog;
    ['rib', 'ref', 'axes'].forEach(ctx.clear);
    const XS = 10, YS = 10, DZ = 4, XMAX = ylog ? 8 : 5;
    const Y = (s) => (ylog ? Math.max(0, (Math.log10(Math.max(s, 1e-5)) + 5) / 5) : s) * YS;
    const r = v.radius * 1.3;
    let X0 = clamp((v.target.x - r) / XS, 0, XMAX), X1 = clamp((v.target.x + r) / XS, 0, XMAX); if (X1 - X0 < 0.02) { X0 = 0; X1 = XMAX; }
    const NS = 1200, lines = [];
    const n = z - a + 1;
    for (let i = 0; i < n; i++) {
      const k = a + i, g = scaledGaps(k, W), zz = i * DZ;
      const t = n > 1 ? i / (n - 1) : 0, col = mix(hex(0xa9cdf5), hex(0x0b3f7a), t);
      const pos = new Float32Array((NS + 1) * 6), cl = new Float32Array((NS + 1) * 6), line = [], ref = [];
      for (let j = 0; j <= NS; j++) {
        const x = X0 + (X1 - X0) * j / NS, sv = above(g, x), y = Y(sv);
        pos.set([x * XS, 0, zz, x * XS, y, zz], 6 * j); cl.set([...col, ...col], 6 * j);
        line.push(x * XS, y, zz + 0.01); ref.push(x * XS, Y(Math.exp(-x)), zz + 0.02);
      }
      const idx = []; for (let j = 0; j < NS; j++) { const p = 2 * j; idx.push(p, p + 2, p + 1, p + 1, p + 2, p + 3); }
      const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setAttribute('color', new THREE.BufferAttribute(cl, 3)); geo.setIndex(idx);
      ctx.mesh('rib', geo, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, transparent: true, opacity: 0.88, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }), 0);
      ctx.lines('rib', line, 0x0b1a33, { order: 1 });
      ctx.lines('ref', ref, 0xf47230, { order: 2 });
      // hover: one point per sample along the top edge
      const lp = []; const NL = 120; const labs = [];
      for (let j = 0; j <= NL; j++) { const x = X0 + (X1 - X0) * j / NL, sv = above(g, x); lp.push(x * XS, Y(sv), zz); labs.push(`near 10^${k}: ${fmt(g.length)} gaps\nshare longer than ${x.toFixed(3)} × average: ${(sv * 100).toFixed(2)}%\nrandom waiting e^(−x): ${(Math.exp(-x) * 100).toFixed(2)}%`); }
      ctx.points('rib', lp, colourArray(NL + 1, () => col), { size: 0.15, minPx: 1.5, label: (q) => labs[q] });
      text(ctx, 'axes', `near 10^${k}`, -5.5, 1, zz, 1.1, '#c9ccd6');
      lines.push(`10^${k}: ${fmt(g.length)} gaps, ${(above(g, 2) * 100).toFixed(1)}% longer than 2× average`);
    }
    for (let x = 0; x <= XMAX; x++) text(ctx, 'axes', String(x), x * XS, -0.9, (n - 1) * DZ + 2.5, 1.1, '#8a93a6');
    text(ctx, 'axes', 'gap ÷ ln p (1 = average gap) →', XMAX * XS / 2, -2.4, (n - 1) * DZ + 2.5, 1.2, '#8a93a6');
    if (ylog) for (let e = 0; e >= -4; e--) text(ctx, 'axes', e === 0 ? '100%' : `${10 ** (2 + e) >= 1 ? 10 ** (2 + e) : (10 ** (2 + e)).toFixed(e + 4 > 0 ? 0 : 2)}%`, -2, Y(10 ** e), -2, 0.9, '#8a93a6');
    return `x from ${X0.toFixed(2)} to ${X1.toFixed(2)} (${NS} samples per ribbon)\n` + lines.join('\n') + `\nrandom waiting: ${(Math.exp(-2) * 100).toFixed(1)}%`;
  },
};

// ============================================================== 8. spectrum
const specCache = {};
const spectrum = {
  title: 'The sound of the primes',
  back: [SEE + '#14-the-sound-of-the-primes', 'Seeing primes'],
  blurb: 'Turn the numbers 0 to N − 1 into a drum beat: 1 for a prime, 0 otherwise. A Fourier transform splits that beat into rhythms, as a music app splits a song into frequencies. The height of the curve is how strong each rhythm is (log scale).',
  params: [
    { id: 'k', label: 'Numbers 0 to N − 1, N = 2^', min: 12, max: 22, step: 1, value: 20, fmt: (k) => `${k} (${fmt(2 ** k)})` },
    { id: 'q', label: 'Label rhythms a/q with q up to', min: 2, max: 30, step: 1, value: 12 },
    { id: 'odd', label: 'Leave out the even numbers (removes the rhythm 1/2)', type: 'check', value: false },
  ],
  layers: [
    { id: 'curve', label: 'Strength of each rhythm', color: '#257de0' },
    { id: 'peaks', label: 'Rhythms a/q (colour = q)', color: '#f47230' },
    { id: 'axes', label: 'Labels', color: '#8a93a6' },
  ],
  findings: [
    'The primes "hum" at rhythms a/q with small q: every 2nd number, every 3rd, every 6th, 5th, 10th, 7th … The strongest come from the smallest primes, because primes avoid multiples of 2, 3, 5 and 7.',
    'There is no spike at 1/4, 1/8 or 1/9: q with a repeated prime factor give (almost) nothing. The spike at a/q has strength close to (μ(q)/φ(q))², which is zero when q has a square factor.',
    'Zoom in anywhere: the visible stretch is redrawn from the full transform, down to single frequency bins, so the "noise" between spikes resolves into exact values instead of a blur.',
    'How sure: Proven. The spike positions and heights follow from the prime number theorem for arithmetic progressions.',
  ],
  camera: () => ({ pos: [50, 24, 105], target: [50, 21, 0] }),
  build(ctx, v) {
    const k = ctx.params.k, N = 2 ** k, odd = ctx.params.odd;
    ['curve', 'peaks', 'axes'].forEach(ctx.clear);
    const key = k + ':' + odd;
    if (specCache.key !== key) {
      const s = sieveTo(N + 1), re = new Float64Array(N), im = new Float64Array(N);
      let mean = 0; for (let i = 0; i < N; i++) { re[i] = s.isP(i) ? 1 : 0; mean += re[i]; }
      if (odd) { let mo = 0, c = 0; for (let i = 1; i < N; i += 2) { mo += re[i]; c++; } mo /= c; for (let i = 0; i < N; i++) re[i] = i % 2 ? re[i] - mo : 0; }
      else { mean /= N; for (let i = 0; i < N; i++) re[i] -= mean; }
      M.fft(re, im);
      const P = new Float64Array(N / 2 + 1); let mx = 0;
      for (let i = 0; i <= N / 2; i++) { P[i] = re[i] * re[i] + im[i] * im[i]; if (i > 0 && P[i] > mx) mx = P[i]; }
      for (let i = 0; i <= N / 2; i++) P[i] /= mx;
      specCache.key = key; specCache.P = P;
    }
    const P = specCache.P, XS = 200, Y = (p) => (Math.log10(Math.max(p, 1e-7)) + 7) * 6;
    const r = v.radius * 1.3;
    let i0 = clamp(Math.floor((v.target.x - r) / XS * N), 0, N / 2), i1 = clamp(Math.ceil((v.target.x + r) / XS * N), 0, N / 2);
    if (i1 - i0 < 8) { i0 = 0; i1 = N / 2; }
    const cnt = i1 - i0 + 1, COLS = 5000;
    if (cnt <= COLS) {
      const pos = []; for (let i = i0; i <= i1; i++) pos.push(i / N * XS, Y(P[i]), 0);
      ctx.lines('curve', pos, 0x4f9dff, {});
      ctx.points('curve', pos, colourArray(cnt, () => S.blue), { size: 0.05, minPx: cnt < 600 ? 3 : 1, label: (j) => `rhythm ${(i0 + j)}/${N} = ${((i0 + j) / N).toFixed(6)}\nstrength ${P[i0 + j].toExponential(3)} (tallest = 1)` });
    } else {
      const seg = [], per = cnt / COLS;
      for (let c = 0; c < COLS; c++) {
        const a = i0 + Math.floor(c * per), b = Math.min(i1, i0 + Math.floor((c + 1) * per) - 1); let lo = Infinity, hi = -Infinity;
        let lsum = 0; for (let i = a; i <= b; i++) { const y = Y(P[i]); lsum += y; if (y > hi) hi = y; }
        lo = lsum / (b - a + 1); // band from the typical level (mean of log strength) up to the loudest rhythm
        const x = (a + b) / 2 / N * XS; seg.push(x, lo, 0, x, hi, 0);
      }
      ctx.lines('curve', seg, 0x4f9dff, { segments: true });
    }
    const pk = [], pc = [], pl = [];
    for (let q = 2; q <= ctx.params.q; q++) for (let a = 1; a < q; a++) {
      if (M.gcd(a, q) !== 1 || a / q > 0.5) continue;
      const i = Math.round(a / q * N); let vv = 0; for (let t = Math.max(0, i - 2); t <= Math.min(N / 2, i + 2); t++) vv = Math.max(vv, P[t]);
      const x = i / N * XS; if (x < v.target.x - r || x > v.target.x + r) continue;
      pk.push(x, Y(vv), 0.05); pc.push(...hsl((q - 2) / 30, 0.8, 0.6));
      const mu = M.mobius(q), phq = M.totient(q);
      pl.push(`rhythm ${a}/${q}: strength ${vv.toExponential(3)}\nprediction (μ(q)/φ(q))² / (μ(2)/φ(2))² = ${((mu / phq) ** 2).toFixed(4)}${odd ? ' (even numbers left out, so 1/2 is gone)' : ''}`);
      if (vv > 3e-3) text(ctx, 'axes', `${a}/${q}`, x, Y(vv) + 1.6, 0.1, 1.3, '#e8ecf3');
    }
    ctx.points('peaks', pk, new Float32Array(pc), { size: 0.7, minPx: 4, order: 3, label: (j) => pl[j] });
    for (let e = 0; e >= -6; e -= 2) { ctx.lines('axes', [0, Y(10 ** e), -0.05, 100, Y(10 ** e), -0.05], 0x2c3346, {}); text(ctx, 'axes', `10^${e}`, -4, Y(10 ** e), 0, 1.2, '#8a93a6'); }
    text(ctx, 'axes', 'rhythm (1/2 = every 2nd number, 1/3 = every 3rd …) →', 50, -3, 0, 1.6, '#8a93a6');
    return `${fmt(N)} numbers, ${fmt(N / 2 + 1)} rhythms\nshowing ${fmt(cnt)} of them${cnt > COLS ? ` (each column spans its typical to its loudest rhythm; zoom in for single rhythms)` : ' (every one)'}`;
  },
};

export const SEEING = { landscape, wheel, hilbert, sunflower, dial, digits, gapshape, spectrum };
export const SEEING_ORDER = ['landscape', 'wheel', 'hilbert', 'sunflower', 'dial', 'digits', 'gapshape', 'spectrum'];
