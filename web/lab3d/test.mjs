import * as M from './src/math.js';
import assert from 'node:assert';
// sieve and MR
const P = M.primesUpTo(1e6); assert.equal(P.length, 78498);
const s = M.sieve(1e7); let c = 0; for (let k = 0; k <= 1e7; k++) if (s.isP(k)) c++; assert.equal(c, 664579);
for (let k = 0; k < 2e5; k++) assert.equal(M.isPrime(k), s.isP(k), 'MR small ' + k);
for (let k = 1e9; k < 1e9 + 2e4; k++) assert.equal(M.isPrime(k), M.primesInWindow(k, k + 1).length === 1);
assert.equal(M.primesInWindow(1e12, 1e12 + 1e6).length, 36249); // pi(1e12+1e6)-pi(1e12)
assert(M.isPrime(2 ** 53 - 111) === true); // largest prime below 2^53
assert(M.isPrime(2 ** 53 - 113) === false);
// Ulam cube bijection on shells up to k=6
const seen = new Set(); const R = 6;
for (let x = -R; x <= R; x++) for (let y = -R; y <= R; y++) for (let z = -R; z <= R; z++) seen.add(M.ulamCubeN(x, y, z));
assert.equal(seen.size, 13 ** 3); assert.equal(Math.min(...seen), 1); assert.equal(Math.max(...seen), 13 ** 3);
// Gaussian primes with norm <= 1000: count first-quadrant-with-axis classes; compare with brute
let g = 0; for (let a = -40; a <= 40; a++) for (let b = -40; b <= 40; b++) if (a * a + b * b <= 1000 && M.isGaussianPrime(a, b)) g++;
// brute count: rational primes p<=1000 split: p=2 -> 4 elements norm 2; p=1 mod 4 -> 8 elements norm p; p=3 mod 4 with p^2<=1000 -> 4 elements
let gb = 0; for (const p of M.primesUpTo(1000)) { if (p === 2) gb += 4; else if (p % 4 === 1) gb += 8; else if (p * p <= 1000) gb += 4; }
assert.equal(g, gb);
let e = 0; for (let a = -40; a <= 40; a++) for (let b = -40; b <= 40; b++) if (a * a - a * b + b * b <= 1000 && M.isEisensteinPrime(a, b)) e++;
let eb = 0; for (const p of M.primesUpTo(1000)) { if (p === 3) eb += 6; else if (p % 3 === 1) eb += 12; else if (p * p <= 1000) eb += 6; }
assert.equal(e, eb);
// zeta: known values
const close = (a, b, tol) => assert(Math.abs(a - b) < tol, `${a} vs ${b}`);
close(M.zeta(2, 0)[0], Math.PI ** 2 / 6, 1e-12);
close(M.zeta(0, 0)[0], -0.5, 1e-10);
close(M.zeta(-1, 0)[0], -1 / 12, 1e-10);
const z = M.zeta(0.5, 100); close(z[0], 2.692619885681324, 1e-9); close(z[1], -0.0203860296567, 1e-9);
const z2 = M.zeta(0.5, 1000); close(z2[0], 0.356334367194, 1e-8); close(z2[1], 0.931997831232, 1e-8);
const zs = M.zetaZeros(0, 50);
const known = [14.134725141734693, 21.022039638771555, 25.01085758014569, 30.424876125859513, 32.93506158773919, 37.586178158825671, 40.918719012147495, 43.327073280914999, 48.005150881167159, 49.773832477672302];
assert.equal(zs.length, 10); zs.forEach((v, i) => close(v, known[i], 1e-9));
console.log('all math tests passed');
const z3 = M.zeta(-3, 50); close(z3[0], -1116.7403422286238, 1e-6); close(z3[1], -743.11768891862636, 1e-6);
const z4 = M.zeta(0.2, 5); close(z4[0], 0.66191692251601132, 1e-11); close(z4[1], 0.26608978932655678, 1e-11);
console.log('extra zeta ok');
// layouts used by the Seeing-primes scenes
{
  let x = 0, y = 0, n = 1, step = 1, d = 0; const dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]];
  assert.equal(M.ulamN(0, 0), 1);
  while (n < 40000) { for (let r = 0; r < 2; r++) { const [dx, dy] = dirs[d % 4]; for (let s2 = 0; s2 < step && n < 40000; s2++) { x += dx; y += dy; n++; assert.equal(M.ulamN(x, y), n); } d++; } step++; }
  for (const o of [1, 4, 8]) { const N = 4 ** o, seen = new Set(); for (let k = 0; k < N; k++) { const [a, b] = M.hilbertD2xy(o, k); assert.equal(M.hilbertXy2d(o, a, b), k); seen.add(a * 4096 + b); if (k) { const [c, e] = M.hilbertD2xy(o, k - 1); assert.equal(Math.abs(a - c) + Math.abs(b - e), 1); } } assert.equal(seen.size, N); }
  // aligned 2^j blocks of the Hilbert curve hold one run of 4^j consecutive indices
  for (let bx = 0; bx < 16; bx++) for (let by = 0; by < 16; by++) { const ds = []; for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) ds.push(M.hilbertXy2d(6, bx * 4 + i, by * 4 + j)); ds.sort((a, b) => a - b); assert.equal(ds[15] - ds[0], 15); assert.equal(ds[0] % 16, 0); }
  const N = 256, re = new Float64Array(N), im = new Float64Array(N); for (let i = 0; i < N; i++) re[i] = Math.cos(i * 0.7) + (i % 5);
  const r0 = Float64Array.from(re); M.fft(re, im);
  for (let k = 0; k < N; k += 7) { let a = 0, b = 0; for (let i = 0; i < N; i++) { a += r0[i] * Math.cos(-2 * Math.PI * k * i / N); b += r0[i] * Math.sin(-2 * Math.PI * k * i / N); } close(a, re[k], 1e-9); close(b, im[k], 1e-9); }
  assert.deepEqual([1, 2, 6, 10, 12, 30, 210, 360].map(M.totient), [1, 1, 2, 4, 4, 8, 48, 96]);
  assert.deepEqual([1, 2, 4, 6, 9, 30, 210].map(M.mobius), [1, -1, 0, 1, 0, -1, 1]);
  console.log('layout tests ok');
}
