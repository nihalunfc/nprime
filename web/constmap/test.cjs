// Checks the physics in map.js against nprime/constants.py results and textbook values.
// Usage: node web/constmap/test.cjs [map-data.json]
const assert = require('node:assert');
const path = require('node:path');
const fs = require('node:fs');
const { PHYS } = require('./map.js');
const close = (a, b, tol, m) => assert(Math.abs(a - b) <= tol, `${m}: ${a} vs ${b}`);
const dataPath = process.argv[2];
const D = dataPath ? JSON.parse(fs.readFileSync(dataPath, 'utf8')) : null;
if (D) PHYS.init(D.constants);
// low energy: 137.036; leading-log at m_Z matches python (128.38)
close(PHYS.at(1e-4).alphaInv, 137.035999177, 1e-9, '1/alpha at 0');
close(PHYS.qedInv(PHYS.mZ), D ? D.constants.running.qed_at_mZ : 128.382, 1e-3, '1/alpha leading log at mZ');
// above m_Z the MS-bar value starts at 127.951 and sin^2 at 0.23122, alpha_s 0.118
const z = PHYS.at(PHYS.mZ * 1.0000001);
close(z.alphaInv, 127.951, 1e-3, '1/alpha MS-bar at mZ'); close(z.sin2, 0.23122, 1e-5, 'sin2'); close(1 / z.asInv, 0.118, 1e-5, 'alpha_s');
// below m_Z alpha_s grows and is continuous at m_Z; undefined below 1 GeV
close(PHYS.asInvLow(PHYS.mZ), 1 / 0.118, 1e-9, 'alpha_s continuous');
const a10 = 1 / PHYS.asInvLow(10); assert(a10 > 0.16 && a10 < 0.19, 'alpha_s(10 GeV) ~ 0.17-0.18, got ' + a10);
assert(Number.isNaN(PHYS.asInvLow(0.5)), 'alpha_s below 1 GeV is undefined');
// closest approach of the three couplings matches python
let best = [1e9, 0];
for (let lq = Math.log10(PHYS.mZ); lq <= 19; lq += 0.0005) { const r = PHYS.at(10 ** lq); if (r.gap < best[0]) best = [r.gap, lq]; }
if (D) { close(best[0], D.constants.running.closest_gap, 0.02, 'closest gap'); close(best[1], D.constants.running.closest_log10Q, 0.15, 'closest log10 Q'); }
// gravity: proton value at rest, ~1 at Planck energy
close(PHYS.at(1e-3).aG, 5.906e-39, 0.01e-39, 'alpha_G protons');
close(PHYS.at(PHYS.EPlanck).aG, 1, 1e-9, 'alpha_G at Planck');
if (D) {
  const th = D.constants.thermal;
  close(PHYS.thermal(2.7255, th).n, 410.7, 0.5, 'CMB photons per cm3');
  close(PHYS.thermal(1, th).P, 5.670374419e-8, 1e-16, 'sigma');
  close(PHYS.casimir(1e-6, th), 1.3e-3, 0.01e-3, 'Casimir at 1 um');
  // data sanity: every edge end exists, every node has text
  const ids = new Set(D.nodes.map(n => n.id));
  for (const e of D.edges) assert(ids.has(e.a) && ids.has(e.b) && D.types[e.type] && e.text, 'edge ' + e.a + '-' + e.b);
  for (const n of D.nodes) assert(n.blurb && n.primes && D.kinds[n.kind], 'node ' + n.id);
}
console.log('constmap physics ok', D ? '(with data)' : '(no data)', 'closest', best[0].toFixed(3), 'at 10^' + best[1].toFixed(2));
