// N Prime 3D lab: number theory kernels. Pure JS, no dependencies, tested in test.mjs.

// ---------- primes ----------
// Odd-only bit sieve up to n (inclusive). isP(k) answers for 0 <= k <= n.
export function sieve(n) {
  n = Math.max(2, Math.floor(n));
  const m = (n >> 1) + 1; // index i <-> 2i+1
  const bits = new Uint8Array((m >> 3) + 1);
  const lim = Math.floor(Math.sqrt(n));
  for (let i = 1; 2 * i + 1 <= lim; i++) {
    if (bits[i >> 3] & (1 << (i & 7))) continue;
    const p = 2 * i + 1;
    for (let j = (p * p) >> 1; j < m; j += p) bits[j >> 3] |= 1 << (j & 7);
  }
  const isP = (k) => (k === 2) || (k > 2 && (k & 1) === 1 && k <= n && !(bits[k >> 1 >> 3] & (1 << ((k >> 1) & 7))));
  // k may exceed 2^31 for the bit ops above, so use a safe variant for big k
  const isPbig = (k) => {
    if (k === 2) return true;
    if (k < 2 || k % 2 === 0 || k > n) return false;
    const i = (k - 1) / 2;
    return !(bits[Math.floor(i / 8)] & (1 << (i % 8)));
  };
  return { n, isP: n < 2 ** 31 ? isP : isPbig, bits };
}

export function primesUpTo(n) {
  const s = sieve(n);
  const out = [];
  if (n >= 2) out.push(2);
  for (let k = 3; k <= n; k += 2) if (s.isP(k)) out.push(k);
  return out;
}

// Primes in [lo, hi) by segmented sieve; works for hi up to ~1e15 (window <= ~5e7).
export function primesInWindow(lo, hi) {
  lo = Math.max(2, Math.floor(lo)); hi = Math.floor(hi);
  if (hi <= lo) return [];
  const base = primesUpTo(Math.floor(Math.sqrt(hi)) + 1);
  const W = hi - lo;
  const comp = new Uint8Array(W);
  for (const p of base) {
    let s = Math.max(p * p, Math.ceil(lo / p) * p);
    for (let j = s; j < hi; j += p) comp[j - lo] = 1;
  }
  const out = [];
  for (let i = 0; i < W; i++) if (!comp[i] && lo + i >= 2) out.push(lo + i);
  return out;
}

// Deterministic Miller-Rabin for n < 2^53 (bases valid to 3.3e24).
const MR_BASES = [2n, 3n, 5n, 7n, 11n, 13n, 17n, 19n, 23n, 29n, 31n, 37n];
function powmodBig(b, e, m) { let r = 1n; b %= m; while (e > 0n) { if (e & 1n) r = r * b % m; b = b * b % m; e >>= 1n; } return r; }
function mulmodNum(a, b, m) { return (a * b) % m; } // safe when m < 2^26.5
function powmodNum(b, e, m) { let r = 1; b %= m; while (e > 0) { if (e & 1) r = mulmodNum(r, b, m); b = mulmodNum(b, b, m); e = Math.floor(e / 2); } return r; }
const SMALL = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];
export function isPrime(n) {
  if (n < 2) return false;
  for (const p of SMALL) { if (n === p) return true; if (n % p === 0) return false; }
  if (n < 2209) return true;
  if (n < 9.4e7) { // numbers fit: a*b < 2^53
    let d = n - 1, s = 0; while (d % 2 === 0) { d /= 2; s++; }
    for (const a of [2, 3, 5, 7]) {
      let x = powmodNum(a, d, n);
      if (x === 1 || x === n - 1) continue;
      let ok = false;
      for (let r = 1; r < s; r++) { x = mulmodNum(x, x, n); if (x === n - 1) { ok = true; break; } }
      if (!ok) return false;
    }
    return true; // bases 2,3,5,7 are deterministic below 3.2e9
  }
  const N = BigInt(n); let d = N - 1n, s = 0; while ((d & 1n) === 0n) { d >>= 1n; s++; }
  for (const a of MR_BASES) {
    let x = powmodBig(a, d, N);
    if (x === 1n || x === N - 1n) continue;
    let ok = false;
    for (let r = 1; r < s; r++) { x = x * x % N; if (x === N - 1n) { ok = true; break; } }
    if (!ok) return false;
  }
  return true;
}

export const gcd = (a, b) => { a = Math.abs(a); b = Math.abs(b); while (b) [a, b] = [b, a % b]; return a; };

// ---------- Gaussian and Eisenstein primes ----------
// a+bi is a Gaussian prime iff (a,b != 0 and a^2+b^2 prime) or (one is 0 and the other is +-q, q prime, q = 3 mod 4).
export function isGaussianPrime(a, b, isP = isPrime) {
  a = Math.abs(a); b = Math.abs(b);
  if (a === 0) return b % 4 === 3 && isP(b);
  if (b === 0) return a % 4 === 3 && isP(a);
  return isP(a * a + b * b);
}
// a + b*w, w = e^{2 pi i/3}. Norm a^2 - ab + b^2. Prime iff norm is prime, or it is an associate
// of a rational prime q = 2 mod 3 (associates: (q,0),(0,q),(q,q) and negatives).
export function isEisensteinPrime(a, b, isP = isPrime) {
  const N = a * a - a * b + b * b;
  if (isP(N)) return true;
  let q = 0;
  if (b === 0) q = Math.abs(a); else if (a === 0) q = Math.abs(b); else if (a === b) q = Math.abs(a);
  return q > 0 && q % 3 === 2 && isP(q);
}

// ---------- Ulam cube: shells of the max-norm, numbered from the centre ----------
// n = 1 at the origin. Shell k (max(|x|,|y|,|z|) = k) holds n in ((2k-1)^3, (2k+1)^3].
// Inside a shell: bottom face z=-k row by row, then the side rings z=-k+1..k-1 (each ring walked
// like one ring of the 2D Ulam spiral), then the top face z=k.
export function ulamCubeN(x, y, z) {
  const k = Math.max(Math.abs(x), Math.abs(y), Math.abs(z));
  if (k === 0) return 1;
  const s = 2 * k + 1, base = (2 * k - 1) ** 3;
  let idx;
  if (z === -k) idx = (y + k) * s + (x + k);
  else if (z === k) idx = s * s + (2 * k - 1) * 8 * k + (y + k) * s + (x + k);
  else idx = s * s + (z + k - 1) * 8 * k + ringIndex(x, y, k);
  return base + idx + 1;
}
export function ringIndex(x, y, k) {
  if (x === k && y > -k) return y + k - 1;
  if (y === k) return 2 * k + (k - 1 - x);
  if (x === -k) return 4 * k + (k - 1 - y);
  return 6 * k + (x + k - 1); // y === -k
}

// ---------- complex helpers and the Riemann zeta function ----------
// Euler-Maclaurin summation, valid for all s != 1 used here (sigma in [-4, 6], any t).
const B2 = [1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730, 7 / 6, -3617 / 510, 43867 / 798, -174611 / 330, 854513 / 138, -236364091 / 2730];
export function zeta(sr, si) {
  const at = Math.abs(si);
  const N = Math.max(12, Math.ceil(0.5 * at + 15 + 2 * Math.max(0, -sr)));
  let re = 0, im = 0;
  for (let k = 1; k < N; k++) { // k^{-s} = exp(-s ln k)
    const l = Math.log(k), m = Math.exp(-sr * l), a = -si * l;
    re += m * Math.cos(a); im += m * Math.sin(a);
  }
  const lN = Math.log(N);
  const mN = Math.exp(-sr * lN), aN = -si * lN; // N^{-s}
  const nr = mN * Math.cos(aN), ni = mN * Math.sin(aN);
  // N^{1-s}/(s-1)
  const q = (sr - 1) ** 2 + si * si;
  const ar = N * nr, ai = N * ni; // N^{1-s}
  re += (ar * (sr - 1) + ai * si) / q; im += (ai * (sr - 1) - ar * si) / q;
  // + N^{-s}/2
  re += nr / 2; im += ni / 2;
  // + sum_j B_{2j}/(2j)! * s(s+1)...(s+2j-2) * N^{-s-2j+1}
  let pr = sr, pi = si; // running product s(s+1)...(s+2j-2)
  let fact = 2; // (2j)!
  let tr = nr / N, ti = ni / N; // N^{-s-1}
  for (let j = 1; j <= B2.length; j++) {
    const c = B2[j - 1] / fact;
    re += c * (pr * tr - pi * ti); im += c * (pr * ti + pi * tr);
    // next: multiply product by (s+2j-1)(s+2j)
    for (const add of [2 * j - 1, 2 * j]) { const r2 = pr * (sr + add) - pi * si; pi = pr * si + pi * (sr + add); pr = r2; }
    fact *= (2 * j + 1) * (2 * j + 2);
    tr /= N * N; ti /= N * N;
  }
  return [re, im];
}

// Riemann-Siegel theta and Hardy Z(t) (real on the critical line; zeros of zeta are its sign changes).
export function theta(t) {
  return t / 2 * Math.log(t / (2 * Math.PI)) - t / 2 - Math.PI / 8 + 1 / (48 * t) + 7 / (5760 * t ** 3);
}
export function hardyZ(t) {
  const [r, i] = zeta(0.5, t), th = theta(t);
  return r * Math.cos(th) - i * Math.sin(th); // Re(e^{i theta} zeta)
}
export function zetaZeros(t0, t1, step = 0.05) {
  const out = [];
  let a = Math.max(t0, 1), za = hardyZ(a);
  for (let b = a + step; b <= t1; b += step) {
    const zb = hardyZ(b);
    if (za === 0 || za * zb < 0) {
      let lo = a, hi = b, flo = za;
      for (let it = 0; it < 50; it++) { const m = (lo + hi) / 2, fm = hardyZ(m); if (flo * fm <= 0) hi = m; else { lo = m; flo = fm; } }
      out.push((lo + hi) / 2);
    }
    a = b; za = zb;
  }
  return out;
}

// ---------- small helpers ----------
export function mulberry32(seed) {
  return function () { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
export function shuffle(arr, rnd) { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }

// ---------- 2D layouts used by the "Seeing primes" scenes ----------
// Square Ulam spiral, n = 1 at the origin, 2 at (1, 0), 3 at (1, 1), anticlockwise (same as nprime.creative).
export function ulamN(x, y) {
  const k = Math.max(Math.abs(x), Math.abs(y));
  return k === 0 ? 1 : (2 * k - 1) ** 2 + ringIndex(x, y, k) + 1;
}
// Hilbert curve on a 2^order grid: index d <-> (x, y). Same convention as nprime.creative.hilbert_d2xy.
export function hilbertD2xy(order, d) {
  let x = 0, y = 0, t = d;
  for (let s = 1; s < 1 << order; s *= 2) {
    const rx = 1 & Math.floor(t / 2), ry = 1 & (t ^ rx);
    if (ry === 0) { if (rx === 1) { x = s - 1 - x; y = s - 1 - y; } const q = x; x = y; y = q; }
    x += s * rx; y += s * ry; t = Math.floor(t / 4);
  }
  return [x, y];
}
export function hilbertXy2d(order, x, y) {
  let d = 0;
  for (let s = (1 << order) >> 1; s > 0; s >>= 1) {
    const rx = (x & s) > 0 ? 1 : 0, ry = (y & s) > 0 ? 1 : 0;
    d += s * s * ((3 * rx) ^ ry);
    // rotate the quadrant back
    if (ry === 0) { if (rx === 1) { x = s - 1 - (x & (s - 1)); y = s - 1 - (y & (s - 1)); } else { x &= s - 1; y &= s - 1; } const q = x; x = y; y = q; }
    else { x &= s - 1; y &= s - 1; }
  }
  return d;
}

// In-place iterative radix-2 complex FFT (length a power of 2).
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang), h = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < h; k++) {
        const a = i + k, b = a + h, xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

export function totient(n) { let r = n; for (let p = 2; p * p <= n; p++) if (n % p === 0) { while (n % p === 0) n /= p; r -= r / p; } if (n > 1) r -= r / n; return r; }
export function mobius(n) { let k = 0; for (let p = 2; p * p <= n; p++) if (n % p === 0) { n /= p; if (n % p === 0) return 0; k++; } if (n > 1) k++; return k % 2 ? -1 : 1; }
