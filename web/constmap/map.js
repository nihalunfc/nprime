/* N Prime: interactive constants map (phase 6, K6). MIT licence.
   Loads map-data.json (written by `nprime constmap`) and draws an SVG network
   of constants and their links, with filters, explanations and a Conditions
   panel (energy, temperature, plate gap). No libraries, runs fully in the browser. */
(function () {
  'use strict';

  // ------------------------------------------------------------ physics (pure functions, tested in test.cjs)
  const PHYS = {
    mZ: 91.188,
    // leading-log QED running of 1/alpha from Q=0 (same fermion list as nprime/constants.py)
    ferm: [[0.000511, 1, 1], [0.10566, 1, 1], [1.77686, 1, 1], [0.30, 3, 4 / 9], [0.30, 3, 1 / 9], [0.50, 3, 1 / 9],
           [1.27, 3, 4 / 9], [4.18, 3, 1 / 9]],
    alpha0inv: 137.035999177,
    aemZ: 1 / 127.951, s2Z: 0.23122, asZ: 0.1180,
    b: [41 / 10, -19 / 6, -7],
    EPlanck: 1.220890e19, // GeV
    mp: 0.93827208943,
    init(c) { if (!c) return; this.alpha0inv = c.alpha0_inv; this.aemZ = c.a_em_mZ; this.s2Z = c.s2_mZ; this.asZ = c.as_mZ; this.mZ = c.mZ;
      if (c.thermal && c.thermal.planck_GeV) this.EPlanck = c.thermal.planck_GeV; if (c.mp_GeV) this.mp = c.mp_GeV; },
    qedInv(Q) { let a = this.alpha0inv; for (const [m, nc, qq] of this.ferm) if (Q > m) a -= 2 / (3 * Math.PI) * nc * qq * Math.log(Q / m); return a; },
    // one-loop SM gauge couplings above m_Z: [1/alpha1 (GUT norm), 1/alpha2, 1/alpha3]
    gauge(Q) {
      const s2 = this.s2Z, a = this.aemZ, L = Math.log(Q / this.mZ);
      const inv0 = [(3 / 5) * (1 - s2) / a, s2 / a, 1 / this.asZ];
      return inv0.map((v, i) => v - this.b[i] / (2 * Math.PI) * L);
    },
    // 1/alpha_s below m_Z: one loop with flavour thresholds (b0 = 11 - 2 nf / 3), undefined below 1 GeV
    asInvLow(Q) {
      if (Q < 1) return NaN;
      const th = [[this.mZ, 5], [4.18, 4], [1.27, 3]];
      let inv = 1 / this.asZ, mu = this.mZ;
      for (let i = 0; i < th.length; i++) {
        const nf = th[i][1], lo = i + 1 < th.length ? th[i + 1][0] : 0;
        const b0 = 11 - 2 * nf / 3, to = Math.max(Q, lo);
        inv += b0 / (2 * Math.PI) * Math.log(to / mu); mu = to;
        if (Q >= lo) break;
      }
      return inv;
    },
    at(Q) {
      const r = { Q };
      if (Q <= this.mZ) {
        r.alphaInv = this.qedInv(Q); r.scheme = 'leading-log QED from Q = 0';
        r.asInv = this.asInvLow(Q); r.sin2 = null;
      } else {
        const g = this.gauge(Q);
        r.inv = g; r.alphaInv = (5 / 3) * g[0] + g[1]; r.scheme = 'MS-bar, one loop';
        r.asInv = g[2]; r.sin2 = g[1] / r.alphaInv;
        r.gap = Math.max(...g) - Math.min(...g);
      }
      r.aG = Q < this.mp ? Math.pow(this.mp / this.EPlanck, 2) : Math.pow(Q / this.EPlanck, 2);
      return r;
    },
    thermal(T, th) { // power per area and photons per cm^3
      const k = th.k, hb = th.hbar, c = th.c;
      return { P: th.sigma_si * T ** 4, n: th.coef_n * Math.pow(k * T / (hb * c), 3) / 1e6 };
    },
    casimir(d, th) { return Math.PI ** 2 * th.hbar * th.c / (240 * d ** 4); },
  };

  if (typeof module !== 'undefined' && module.exports) { module.exports = { PHYS }; return; }

  // ------------------------------------------------------------ helpers
  const COL = { hub: '#ebe4d2', math: '#338ced', prime: '#ebe4d2', phys: '#00a888', cond: '#e76624' };
  const ECOL = { P: '#ebe4d2', T: '#338ced', L: '#00a888', R: '#e76624', N: '#eb6263' };
  const SVGNS = 'http://www.w3.org/2000/svg';
  const S = 62, TOP = 13.4; // layout scale
  const el = (tag, attrs, parent) => { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
  const h = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const sup = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  function sci(v, d = 3) {
    if (v === 0) return '0';
    const a = Math.abs(v);
    if (a >= 1e-3 && a < 1e5) return +v.toPrecision(Math.max(1, d + 1)) + '';
    const ex = Math.floor(Math.log10(a)), m = v / Math.pow(10, ex);
    return m.toFixed(Math.max(0, d - 1)) + ' × 10' + String(ex).split('').map(c => sup[c]).join('');
  }
  function full(v) { // exact-looking value for the panel
    if (v === 0) return '0';
    const a = Math.abs(v);
    if (a >= 1e-3 && a < 1e6) return String(+v.toPrecision(13));
    return sci(v, 9);
  }
  function energyName(Q) {
    const u = [[1e9, 'EeV'], [1e6, 'PeV'], [1e3, 'TeV'], [1, 'GeV'], [1e-3, 'MeV'], [1e-6, 'keV'], [1e-9, 'eV']];
    if (Q >= 1e12) return sci(Q, 2) + ' GeV';
    for (const [f, n] of u) if (Q >= f) return +(Q / f).toPrecision(3) + ' ' + n;
    return sci(Q, 2) + ' GeV';
  }
  function lenName(d) { return d >= 1e-6 ? +(d * 1e6).toPrecision(3) + ' µm' : +(d * 1e9).toPrecision(3) + ' nm'; }

  // ------------------------------------------------------------ app
  const root = document.getElementById('ncm');
  if (!root) return;
  const src = root.dataset.src || 'map-data.json';
  root.innerHTML = '<p class="ncm-loading">Loading the map…</p>';
  fetch(src).then(r => r.json()).then(start).catch(err => { root.innerHTML = '<p class="ncm-loading">Could not load the map data (' + esc(err.message) + ').</p>'; });

  function start(D) {
    PHYS.init(D.constants);
    const th = D.constants.thermal;
    const byId = {}; D.nodes.forEach(n => { byId[n.id] = n; n.links = []; });
    D.edges.forEach((e, i) => { e.i = i; byId[e.a].links.push(e); byId[e.b].links.push(e); });
    const state = { types: new Set(Object.keys(D.types)), kinds: new Set(Object.keys(D.kinds)), sel: null, trace: false, labels: window.innerWidth > 700,
      Q: 1e-4, T: 2.7255, d: 1e-6 };

    // ---- layout
    root.innerHTML = '';
    const bar = h('div', 'ncm-bar'); root.appendChild(bar);
    const search = h('input'); search.type = 'search'; search.placeholder = 'Find a constant (π, α, ζ(3), Casimir…)'; search.setAttribute('aria-label', 'Find a constant');
    bar.appendChild(search);
    const btns = h('div', 'ncm-btns'); bar.appendChild(btns);
    const bTrace = h('button', 'ncm-b', 'Trace the prime routes'); bTrace.type = 'button';
    const bLab = h('button', 'ncm-b', 'Labels'); bLab.type = 'button';
    const bReset = h('button', 'ncm-b', 'Reset view'); bReset.type = 'button';
    btns.append(bTrace, bLab, bReset);

    const chips = h('div', 'ncm-chips'); root.appendChild(chips);
    const tRow = h('div', 'ncm-row', '<span class="ncm-rl">Links</span>'); chips.appendChild(tRow);
    Object.entries(D.types).forEach(([k, v]) => {
      const c = h('button', 'ncm-chip on', '<i class="ncm-line t' + k + '"></i>' + esc(v)); c.type = 'button'; c.dataset.k = k; c.setAttribute('aria-pressed', 'true');
      c.onclick = () => { toggle(state.types, k, c); }; tRow.appendChild(c);
    });
    const kRow = h('div', 'ncm-row', '<span class="ncm-rl">Constants</span>'); chips.appendChild(kRow);
    Object.entries(D.kinds).forEach(([k, v]) => {
      const c = h('button', 'ncm-chip on', '<i class="ncm-dot" style="border-color:' + COL[k] + '"></i>' + esc(v)); c.type = 'button'; c.setAttribute('aria-pressed', 'true');
      c.onclick = () => { toggle(state.kinds, k, c); }; kRow.appendChild(c);
    });
    function toggle(set, k, c) { if (set.has(k)) set.delete(k); else set.add(k); c.classList.toggle('on', set.has(k)); c.setAttribute('aria-pressed', set.has(k)); apply(); }

    const stage = h('div', 'ncm-stage'); root.appendChild(stage);
    const wrap = h('div', 'ncm-svgwrap'); stage.appendChild(wrap);
    const svg = el('svg', { class: 'ncm-svg', role: 'img', 'aria-label': 'Network of constants and their links' }, wrap);
    const zoomBox = h('div', 'ncm-zoom', '<button type="button" data-z="1.25" aria-label="Zoom in">+</button><button type="button" data-z="0.8" aria-label="Zoom out">−</button>');
    wrap.appendChild(zoomBox);
    const hint = h('p', 'ncm-hint', 'Click a circle or a line to read about it. Drag circles to move them, drag the background to pan, scroll or use + and − to zoom.');
    wrap.appendChild(hint);
    const panel = h('aside', 'ncm-panel'); stage.appendChild(panel);

    const gE = el('g', {}, svg), gL = el('g', {}, svg), gN = el('g', {}, svg);
    D.nodes.forEach(n => { n.X = n.x * S; n.Y = (TOP - n.y) * S; });
    const xs = D.nodes.map(n => n.X), ys = D.nodes.map(n => n.Y);
    const home = [Math.min(...xs) - 56, Math.min(...ys) - 56, Math.max(...xs) - Math.min(...xs) + 112, Math.max(...ys) - Math.min(...ys) + 112];
    svg.style.aspectRatio = wrap.clientWidth && wrap.clientWidth < 600 ? '0.85' : (home[2] / home[3]).toFixed(3);
    let vb = home.slice();
    // phones: a taller frame, starting zoomed in on the primes (pinch-free: use + and − or drag)
    const narrow = wrap.clientWidth && wrap.clientWidth < 600;
    if (narrow) { const P = byId.PRIMES, w = home[2] * 0.6, hh = w / 0.85; vb = [P.X - w / 2, P.Y - hh / 2, w, hh]; }
    const setVB = () => svg.setAttribute('viewBox', vb.map(v => v.toFixed(1)).join(' '));
    setVB();

    // edges
    D.edges.forEach(e => {
      e.g = el('g', { class: 'ncm-e t' + e.type, tabindex: 0, role: 'button', 'aria-label': e.label || (byId[e.a].sym + ' to ' + byId[e.b].sym) }, gE);
      e.hit = el('line', { class: 'ncm-hit' }, e.g);
      e.ln = el('line', { class: 'ncm-ln', stroke: ECOL[e.type] }, e.g);
      if (e.label) { e.lg = el('g', { class: 'ncm-lab' }, gL); e.lbg = el('rect', { rx: 4 }, e.lg); e.lt = el('text', { fill: ECOL[e.type] }, e.lg); e.lt.textContent = e.label; e.lg.addEventListener('click', ev => { ev.stopPropagation(); select({ edge: e }); }); }
      e.g.addEventListener('click', ev => { ev.stopPropagation(); select({ edge: e }); });
      e.g.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); select({ edge: e }); } });
    });
    // nodes
    D.nodes.forEach(n => {
      const big = n.kind === 'hub';
      n.r = big ? 50 : 34;
      n.g = el('g', { class: 'ncm-n k' + n.kind, tabindex: 0, role: 'button', 'aria-label': n.name }, gN);
      n.c = el('circle', { r: n.r, stroke: COL[n.kind] }, n.g);
      n.t = el('text', { class: 'ncm-sym', fill: COL[n.kind], 'font-size': big ? 21 : (n.sym.length > 6 ? 14 : n.sym.length > 4 ? 16 : 21) }, n.g);
      n.t.textContent = n.sym;
      n.v = el('text', { class: 'ncm-val' }, n.g);
      n.g.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); select({ node: n }); } });
      n.g.addEventListener('mouseenter', () => hover(n)); n.g.addEventListener('mouseleave', () => hover(null));
      n.g.addEventListener('focus', () => hover(n)); n.g.addEventListener('blur', () => hover(null));
      dragNode(n);
    });

    function place() {
      D.nodes.forEach(n => {
        n.g.setAttribute('transform', `translate(${n.X.toFixed(1)},${n.Y.toFixed(1)})`);
        n.t.setAttribute('y', n.v.textContent ? -3 : 1);
        n.v.setAttribute('y', 14);
      });
      D.edges.forEach(e => {
        const A = byId[e.a], B = byId[e.b];
        for (const l of [e.hit, e.ln]) { l.setAttribute('x1', A.X); l.setAttribute('y1', A.Y); l.setAttribute('x2', B.X); l.setAttribute('y2', B.Y); }
        if (e.lg) {
          const mx = (A.X + B.X) / 2, my = (A.Y + B.Y) / 2;
          e.lt.setAttribute('x', mx); e.lt.setAttribute('y', my + 5);
          const w = e.lt.getComputedTextLength ? e.lt.getComputedTextLength() : e.label.length * 7;
          e.lbg.setAttribute('x', mx - w / 2 - 4); e.lbg.setAttribute('y', my - 10); e.lbg.setAttribute('width', w + 8); e.lbg.setAttribute('height', 20);
        }
      });
    }

    // ---- visibility, hover, trace
    function visibleNode(n) { return state.kinds.has(n.kind); }
    function visibleEdge(e) { return state.types.has(e.type) && visibleNode(byId[e.a]) && visibleNode(byId[e.b]); }
    let traced = null;
    function traceSet() {
      const seen = new Set(['PRIMES']), q = ['PRIMES'], edges = new Set();
      while (q.length) {
        const id = q.shift();
        for (const e of byId[id].links) {
          if (e.type === 'N' || e.type === 'R' || !visibleEdge(e)) continue;
          // a route runs outward from the primes: P and L links only from the constant that feeds
          // the other (a -> b), proven identities (T) both ways
          if (e.type !== 'T' && e.a !== id) continue;
          const o = e.a === id ? e.b : e.a;
          if (!seen.has(o)) { seen.add(o); q.push(o); }
          edges.add(e.i);
        }
      }
      return { nodes: seen, edges };
    }
    function apply() {
      traced = state.trace ? traceSet() : null;
      D.nodes.forEach(n => { n.g.style.display = visibleNode(n) ? '' : 'none'; n.g.classList.toggle('dim', !!traced && !traced.nodes.has(n.id)); n.g.classList.toggle('sel', state.sel && state.sel.node === n); });
      D.edges.forEach(e => {
        const v = visibleEdge(e);
        e.g.style.display = v ? '' : 'none';
        if (e.lg) e.lg.style.display = v && state.labels ? '' : 'none';
        const dim = !!traced && !traced.edges.has(e.i);
        e.g.classList.toggle('dim', dim); if (e.lg) e.lg.classList.toggle('dim', dim);
        e.g.classList.toggle('sel', state.sel && state.sel.edge === e);
      });
      bTrace.classList.toggle('on', state.trace); bLab.classList.toggle('on', state.labels);
      if (traced) hint.textContent = `From the primes, theorems and laws reach ${traced.nodes.size - 1} of the ${D.nodes.length - 1} other circles. Of those, ${[...traced.nodes].filter(i => byId[i].kind === "phys").length} are measured physics. The rest stay dark: no chain of theorems and laws leads to them from the primes.`;
      else hint.textContent = 'Click a circle or a line to read about it. Drag circles to move them, drag the background to pan, scroll or use + and − to zoom.';
    }
    function hover(n) {
      if (state.trace) return;
      const near = new Set(), es = new Set();
      if (n) { near.add(n.id); n.links.forEach(e => { if (visibleEdge(e)) { near.add(e.a); near.add(e.b); es.add(e.i); } }); }
      D.nodes.forEach(m => m.g.classList.toggle('dim', !!n && !near.has(m.id)));
      D.edges.forEach(e => { const d = !!n && !es.has(e.i); e.g.classList.toggle('dim', d); if (e.lg) e.lg.classList.toggle('dim', d); });
    }
    bTrace.onclick = () => { state.trace = !state.trace; apply(); if (state.trace) select({ node: byId.PRIMES }, true); };
    bLab.onclick = () => { state.labels = !state.labels; apply(); };
    bReset.onclick = () => { D.nodes.forEach(n => { n.X = n.x * S; n.Y = (TOP - n.y) * S; }); vb = home.slice(); if (narrow) { const P = byId.PRIMES, w = home[2] * 0.6, hh = w / 0.85; vb = [P.X - w / 2, P.Y - hh / 2, w, hh]; } setVB(); place(); };

    // ---- pan, zoom, drag
    const toSvg = (cx, cy) => { const r = svg.getBoundingClientRect(); return [vb[0] + (cx - r.left) / r.width * vb[2], vb[1] + (cy - r.top) / r.height * vb[3]]; };
    function zoom(f, cx, cy) {
      const r = svg.getBoundingClientRect();
      if (cx == null) { cx = r.left + r.width / 2; cy = r.top + r.height / 2; }
      const [px, py] = toSvg(cx, cy);
      const w = Math.min(Math.max(vb[2] / f, 300), home[2] * 2.5), k = w / vb[2];
      vb = [px - (px - vb[0]) * k, py - (py - vb[1]) * k, vb[2] * k, vb[3] * k]; setVB();
    }
    zoomBox.addEventListener('click', ev => { const z = ev.target.dataset && ev.target.dataset.z; if (z) zoom(+z); });
    svg.addEventListener('wheel', ev => { ev.preventDefault(); zoom(ev.deltaY < 0 ? 1.15 : 1 / 1.15, ev.clientX, ev.clientY); }, { passive: false });
    let pan = null;
    svg.addEventListener('pointerdown', ev => {
      if (ev.target.closest('.ncm-n') || ev.target.closest('.ncm-e') || ev.target.closest('.ncm-lab')) return;
      pan = { x: ev.clientX, y: ev.clientY, vb: vb.slice(), moved: false }; svg.setPointerCapture(ev.pointerId);
    });
    svg.addEventListener('pointermove', ev => {
      if (!pan) return; const r = svg.getBoundingClientRect();
      const dx = (ev.clientX - pan.x) / r.width * vb[2], dy = (ev.clientY - pan.y) / r.height * vb[3];
      if (Math.abs(ev.clientX - pan.x) + Math.abs(ev.clientY - pan.y) > 3) pan.moved = true;
      vb = [pan.vb[0] - dx, pan.vb[1] - dy, vb[2], vb[3]]; setVB();
    });
    svg.addEventListener('pointerup', () => { if (pan && !pan.moved) select(null); pan = null; });
    function dragNode(n) {
      let d = null;
      n.g.addEventListener('pointerdown', ev => { ev.stopPropagation(); const [x, y] = toSvg(ev.clientX, ev.clientY); d = { dx: n.X - x, dy: n.Y - y, sx: ev.clientX, sy: ev.clientY, moved: false }; n.g.setPointerCapture(ev.pointerId); });
      n.g.addEventListener('pointermove', ev => {
        if (!d) return;
        if (Math.abs(ev.clientX - d.sx) + Math.abs(ev.clientY - d.sy) > 4) d.moved = true;
        if (d.moved) { const [x, y] = toSvg(ev.clientX, ev.clientY); n.X = x + d.dx; n.Y = y + d.dy; place(); }
      });
      n.g.addEventListener('pointerup', () => { if (d && !d.moved) select({ node: n }); d = null; });
    }

    // ---- search
    const norm = s => s.toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/\s+/g, '');
    const alias = { alpha: 'alpha', 'α': 'alpha', 'fine': 'alpha', 137: 'alpha', pi: 'pi', golden: 'phi', apery: 'zeta3', zeta: 'zeta2', sigma: 'sigma', stefan: 'sigma', blackbody: 'ngamma', photon: 'ngamma', cmb: 'ngamma', gravity: 'aG', higgs: 'mhz', muon: 'mmu', tau: 'mtau', proton: 'mu', neutron: 'mnp', koide: 'mtau', bose: 'bec', condensate: 'bec', superconductor: 'bcs', bcs: 'bcs', domino: 'dimers', debye: 'debye', lorenz: 'lorenz', wiedemann: 'lorenz', energy: 'energy', temperature: 'temp', chaos: 'delta', twin: 'C2', brun: 'B2', artin: 'A', catalan: 'G', mertens: 'M', euler: 'e' };
    function find(q) {
      q = norm(q); if (!q) return null;
      for (const n of D.nodes) if (norm(n.sym) === q) return n;
      if (alias[q] && byId[alias[q]]) return byId[alias[q]];
      for (const n of D.nodes) if (norm(n.sym).startsWith(q) || norm(n.name).includes(q)) return n;
      for (const k in alias) if (k.startsWith(q)) return byId[alias[k]];
      return null;
    }
    search.addEventListener('keydown', ev => { if (ev.key === 'Enter') { const n = find(search.value); if (n) { if (!visibleNode(n)) { state.kinds.add(n.kind); kRow.querySelectorAll('.ncm-chip').forEach((c, i) => { const k = Object.keys(D.kinds)[i]; c.classList.toggle('on', state.kinds.has(k)); }); } select({ node: n }); centre(n); } } });
    function centre(n) { vb = [n.X - vb[2] / 2, n.Y - vb[3] / 2, vb[2], vb[3]]; setVB(); }

    // ---- panel
    const typeBadge = t => `<span class="ncm-badge t${t}">${esc(D.types[t])}</span>`;
    const kindBadge = k => `<span class="ncm-badge k${k}">${esc(D.kinds[k])}</span>`;
    function linkList(n) {
      if (!n.links.length) return '<p class="ncm-muted">No known link to any other constant on this map. A missing line means "no link known", not "no link exists".</p>';
      return '<ul class="ncm-links">' + n.links.map(e => {
        const o = byId[e.a === n.id ? e.b : e.a];
        return `<li><button type="button" class="ncm-link" data-e="${e.i}"><i class="ncm-line t${e.type}"></i><b>${esc(o.sym)}</b> ${esc(e.label || '')}<span class="ncm-lt">${esc(D.types[e.type])}</span></button></li>`;
      }).join('') + '</ul>';
    }
    function searchTable(n) {
      if (!n.search) return '';
      const rows = n.search.map(r => `<tr><td>${esc(r.alphabet)}</td><td>${esc(r.best)}</td><td>${sci(r.relerr, 2)}</td><td>${r.p < 1e-3 ? sci(r.p, 2) : r.p.toFixed(3)}</td><td>${r.p_holm < 0.05 ? '<b class="ok">real</b>' : 'chance'}</td></tr>`).join('');
      const any = n.search.some(r => r.p_holm < 0.05);
      return `<h4>Formula search</h4><p class="ncm-small">${any ? 'A formula beats chance here, and it is a known theorem.' : 'The best formula from each set of building blocks, and how often random numbers of the same size get a fit at least as close (p). None beats chance after correcting for all ' + D.search_summary.tests + ' tests.'}</p>
        <div class="ncm-tw"><table><thead><tr><th>Blocks</th><th>Best formula</th><th>Error</th><th>p</th><th>Verdict</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    }
    function cfDigits(n) {
      let s = '';
      if (n.cf) s += `<h4>Primes in its continued fraction</h4><p class="ncm-small">First terms: ${n.cf.head.join(', ')}, … Of ${n.cf.n.toLocaleString()} terms, ${(n.cf.prime_share * 100).toFixed(1)}% are prime (typical number: 36.6%, z = ${n.cf.z.toFixed(1)}).${Math.abs(n.cf.z) > 4 ? ' Far from typical, for a reason that is not about primes (see the constants page).' : ' Typical: no hidden primes.'}</p>`;
      if (n.digits) s += `<p class="ncm-small">Prime prefixes in its first ${n.digits.prefixes_tested} digits: ${n.digits.count} (lengths ${n.digits.prime_prefix_lengths.join(', ')}), about the 3 expected by chance.</p>`;
      return s;
    }
    function condNow(n) {
      const r = PHYS.at(state.Q);
      if (n.id === 'alpha') return `At ${energyName(state.Q)}: 1/α = ${r.alphaInv.toFixed(3)} (${r.scheme}).`;
      if (n.id === 'as') return isNaN(r.asInv) ? `At ${energyName(state.Q)}: below 1 GeV the strong force is too strong for this formula: quarks are locked inside protons and neutrons.` : `At ${energyName(state.Q)}: αs = ${(1 / r.asInv).toFixed(4)} (one loop).`;
      if (n.id === 'sin2') return r.sin2 == null ? 'Below 91 GeV this map holds it at 0.23122; measured at very low energy it is about 0.2386.' : `At ${energyName(state.Q)}: sin²θ = ${r.sin2.toFixed(4)} (one loop).`;
      if (n.id === 'aG') return `At ${energyName(Math.max(state.Q, PHYS.mp))}: αG = ${sci(r.aG, 3)}${state.Q < PHYS.mp ? ' (two protons at rest)' : ''}.`;
      if (n.id === 'sigma') { const t = PHYS.thermal(state.T, th); return `At ${state.T.toPrecision(4)} K a black surface gives off σT⁴ = ${sci(t.P, 3)} W per m².`; }
      if (n.id === 'ngamma') { const t = PHYS.thermal(state.T, th); return `At ${state.T.toPrecision(4)} K: ${sci(t.n, 3)} photons per cm³.`; }
      if (n.id === 'casimir') return `With a ${lenName(state.d)} gap: ${sci(PHYS.casimir(state.d, th), 3)} pascals of pull.`;
      return '';
    }
    function nodePanel(n) {
      let s = `<div class="ncm-ph"><span class="ncm-psym" style="color:${COL[n.kind]};border-color:${COL[n.kind]}">${esc(n.sym)}</span><div><h3>${esc(n.name)}</h3>${kindBadge(n.kind)}</div></div>`;
      if (n.value != null) s += `<p class="ncm-value">${full(n.value)}${n.unit ? ' ' + esc(n.unit) : ''}${n.unc ? ` <span class="ncm-muted">± ${sci(n.unc, 2)}</span>` : ''}</p><p class="ncm-src">${esc(n.source || '')}${n.unc === 0 && n.kind !== 'phys' ? ' · exact' : ''}</p>`;
      const cn = condNow(n); if (cn) s += `<p class="ncm-cond">${esc(cn)} <a href="#ncm-conditions">Change it ↓</a></p>`;
      s += `<h4>What it is</h4><p>${esc(n.blurb)}</p><h4>Do the primes take part?</h4><p>${esc(n.primes)}</p>`;
      if (n.more) s += `<p class="ncm-small"><a href="${esc(n.more)}">More in the catalogue of ζ in physics →</a></p>`;
      s += `<h4>Links (${n.links.length})</h4>` + linkList(n);
      s += searchTable(n) + cfDigits(n);
      return s;
    }
    function edgePanel(e) {
      const A = byId[e.a], B = byId[e.b];
      let s = `<div class="ncm-ph"><span class="ncm-line big t${e.type}"></span><div><h3>${esc(A.sym)} — ${esc(B.sym)}</h3>${typeBadge(e.type)}</div></div>`;
      if (e.label) s += `<p class="ncm-value">${esc(e.label)}</p>`;
      s += `<p>${esc(e.text)}</p>`;
      if (e.product) {
        const p = e.product;
        s += `<h4>Checked here with every prime up to x</h4><p class="ncm-small"><b>${esc(p.expr)}</b> → ${esc(p.target)} = ${full(p.value)}<br>${esc(p.theorem)}</p>
          <div class="ncm-tw"><table><thead><tr><th>x</th><th>Error</th><th>Correct digits</th><th></th></tr></thead><tbody>` +
          p.xs.map((x, i) => { const r = p.relerr[i], dg = Math.max(0, -Math.log10(r)); return `<tr><td>${sci(x, 1)}</td><td>${sci(r, 2)}</td><td>${dg.toFixed(1)}</td><td><span class="ncm-bar" style="width:${Math.min(100, dg / 14 * 100).toFixed(0)}%"></span></td></tr>`; }).join('') + '</tbody></table></div>';
      }
      if (e.squarefree) { const q = e.squarefree[e.squarefree.length - 1]; s += `<p class="ncm-small">Check: ${(q.density * 100).toFixed(5)}% of the numbers below ${sci(q.x, 1)} have no repeated prime factor; 6/π² = ${(600 / Math.PI ** 2).toFixed(5)}%.</p>`; }
      if (e.fibonacci) s += `<p class="ncm-small">Checked for ${e.fibonacci.checked.toLocaleString()} primes: ${e.fibonacci.failures.length} exceptions.</p>`;
      if (e.qed) {
        const q = e.qed, names = ['1 loop', '2 loops (ζ(3), ln 2, π²)', '3 loops (ζ(3), ζ(5))', '4 loops', '5 loops'];
        s += `<h4>The pieces of aₑ</h4><div class="ncm-tw"><table><tbody>${q.terms.map((t, i) => `<tr><td>${names[i]}</td><td>${sci(t, 4)}</td></tr>`).join('')}<tr><td>muons, taus, hadrons, weak</td><td>${sci(q.extra, 3)}</td></tr><tr><td><b>Theory</b></td><td><b>${q.value.toFixed(14)}</b></td></tr><tr><td><b>Measured</b></td><td><b>${q.measured.toFixed(14)}</b> ± ${sci(q.unc, 1)}</td></tr></tbody></table></div><p class="ncm-small">Two-loop coefficient C₂ = ${q.C2.toFixed(9)}. Difference: ${(Math.abs(q.value - q.measured) / q.unc).toFixed(1)} times the measurement's uncertainty.</p>`;
      }
      if (e.claims) s += '<h4>The claims, against today\'s measurement</h4><div class="ncm-tw"><table><thead><tr><th>Formula</th><th>Who</th><th>Gives</th><th>Off by</th></tr></thead><tbody>' + e.claims.map(c => `<tr><td>${esc(c.formula)}</td><td>${esc(c.who)}</td><td>${full(c.value)}</td><td class="bad">${Math.round(c.sigma).toLocaleString()} σ</td></tr>`).join('') + '</tbody></table></div><p class="ncm-small">σ is the measurement\'s uncertainty. A real law stays within about 2σ. Measured: ' + full(e.claims[0].measured) + '.</p>';
      if (e.koide) { const k = e.koide; s += `<p class="ncm-small">With today's masses: Q = ${k.value.toFixed(7)} ± ${k.unc.toFixed(7)}, against 2/3 = 0.6666667. That is ${k.sigma.toFixed(1)}σ: still fits.</p>`; }
      if (e.run || e.cond) s += '<p class="ncm-cond"><a href="#ncm-conditions">Open the Conditions panel ↓</a></p>';
      s += `<h4>Ends</h4><ul class="ncm-links"><li><button type="button" class="ncm-link" data-n="${A.id}"><b>${esc(A.sym)}</b> ${esc(A.name)}</button></li><li><button type="button" class="ncm-link" data-n="${B.id}"><b>${esc(B.sym)}</b> ${esc(B.name)}</button></li></ul>`;
      return s;
    }
    function intro() {
      const ss = D.search_summary;
      return `<h3>How to read this map</h3><p>Every circle is a constant. Every line is a link, coloured by what kind of link it is. Cream lines from the big PRIMES circle are theorems where a product or sum over all the primes builds the constant.</p>
        <p><b>Start with</b> <button type="button" class="ncm-link inline" data-n="PRIMES">PRIMES</button>, <button type="button" class="ncm-link inline" data-n="zeta3">ζ(3)</button> (the one door from primes into measured physics) or <button type="button" class="ncm-link inline" data-n="alpha">α⁻¹</button> (137).</p>
        <p class="ncm-small">Numbers come from the phase 6 run (${esc(D.generated.slice(0, 10))}, primes to ${sci(D.primes_upto, 0)}): ${ss.tests} formula tests, ${ss.phys_tests} of them on physical constants. Only ${ss.significant.map(esc).join(', ')} beat chance after correction.</p>`;
    }
    function select(s, keep) {
      state.sel = s;
      if (!keep && state.trace && s && !(s.node && s.node.id === 'PRIMES')) state.trace = false;
      panel.innerHTML = !s ? intro() : s.node ? nodePanel(s.node) : edgePanel(s.edge);
      panel.scrollTop = 0;
      apply();
      if (s && window.innerWidth < 860) panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      if (s && s.node) history.replaceState(null, '', '#' + s.node.id); else if (!s) history.replaceState(null, '', location.pathname);
    }
    panel.addEventListener('click', ev => {
      const b = ev.target.closest('.ncm-link'); if (!b) return;
      if (b.dataset.e != null) select({ edge: D.edges[+b.dataset.e] });
      if (b.dataset.n) { select({ node: byId[b.dataset.n] }); centre(byId[b.dataset.n]); }
    });

    // ---- conditions panel
    const cp = h('section', 'ncm-condp'); cp.id = 'ncm-conditions'; root.appendChild(cp);
    cp.innerHTML = `<h3>Conditions: where constants stop being constant</h3>
      <p class="ncm-small">Move a slider and the values on the map change. The orange lines are the conditions. The constants σ, 2ζ(3)/π² and π²/240 never change; what they multiply does.</p>
      <div class="ncm-sl"><label for="ncm-q">Collision energy <b id="ncm-qv"></b></label><input id="ncm-q" type="range" min="-4" max="19.09" step="0.01" value="-4"><div class="ncm-marks" id="ncm-qm"></div></div>
      <div class="ncm-chart"><svg id="ncm-run" viewBox="0 0 1000 310" role="img" aria-label="Running couplings against energy"></svg></div>
      <div class="ncm-read" id="ncm-read"></div>
      <div class="ncm-two">
        <div class="ncm-sl"><label for="ncm-t">Temperature <b id="ncm-tv"></b></label><input id="ncm-t" type="range" min="0" max="4" step="0.005" value="${Math.log10(2.7255)}"><div class="ncm-marks" id="ncm-tm"></div><p class="ncm-small" id="ncm-tr"></p></div>
        <div class="ncm-sl"><label for="ncm-d">Gap between Casimir plates <b id="ncm-dv"></b></label><input id="ncm-d" type="range" min="-8" max="-5" step="0.01" value="-6"><p class="ncm-small" id="ncm-dr"></p></div>
      </div>`;
    const qS = cp.querySelector('#ncm-q'), tS = cp.querySelector('#ncm-t'), dS = cp.querySelector('#ncm-d');
    const QMARKS = [[0.000511, 'electron'], [PHYS.mp, 'proton'], [PHYS.mZ, 'Z boson'], [13600, 'LHC'], [1e16, 'GUT?'], [PHYS.EPlanck, 'Planck']];
    const TMARKS = [[2.7255, 'CMB'], [77, 'liquid N₂'], [293, 'room'], [5772, 'Sun']];
    function marks(box, list, lo, hi) { box.innerHTML = list.map(([v, n]) => `<button type="button" style="left:${((Math.log10(v) - lo) / (hi - lo) * 100).toFixed(2)}%" data-v="${Math.log10(v)}">${n}</button>`).join(''); }
    marks(cp.querySelector('#ncm-qm'), QMARKS, -4, 19.09); marks(cp.querySelector('#ncm-tm'), TMARKS, 0, 4);
    cp.querySelector('#ncm-qm').addEventListener('click', ev => { const v = ev.target.dataset.v; if (v) { qS.value = v; conds(); } });
    cp.querySelector('#ncm-tm').addEventListener('click', ev => { const v = ev.target.dataset.v; if (v) { tS.value = v; conds(); } });
    [qS, tS, dS].forEach(s => s.addEventListener('input', conds));

    // running chart
    const rs = cp.querySelector('#ncm-run');
    const X0 = 48, X1 = 986, Y0 = 274, Y1 = 14, LQ0 = -4, LQ1 = 19.09, YM = 145;
    const px = lq => X0 + (lq - LQ0) / (LQ1 - LQ0) * (X1 - X0), py = v => Y0 - v / YM * (Y0 - Y1);
    (function drawChart() {
      for (let k = -4; k <= 19; k += 2) { el('line', { x1: px(k), x2: px(k), y1: Y1, y2: Y0, class: 'grid' }, rs); el('text', { x: px(k), y: Y0 + 16, class: 'ax', 'text-anchor': 'middle' }, rs).textContent = '10' + String(k).split('').map(c => sup[c]).join(''); }
      for (let v = 0; v <= 140; v += 20) { el('line', { x1: X0, x2: X1, y1: py(v), y2: py(v), class: 'grid' }, rs); el('text', { x: X0 - 6, y: py(v) + 4, class: 'ax', 'text-anchor': 'end' }, rs).textContent = v; }
      el('text', { x: X1, y: Y0 + 30, class: 'ax', 'text-anchor': 'end' }, rs).textContent = 'energy (GeV)';
      el('text', { x: X0 + 4, y: Y1 + 10, class: 'ax' }, rs).textContent = '1 / strength';
      const curve = (f, lo, hi, cls) => { let d = ''; for (let lq = lo; lq <= hi + 1e-9; lq += 0.05) { const v = f(Math.pow(10, lq)); if (!isFinite(v)) continue; d += (d ? 'L' : 'M') + px(lq).toFixed(1) + ',' + py(v).toFixed(1); } el('path', { d, class: 'cv ' + cls }, rs); };
      const lz = Math.log10(PHYS.mZ);
      curve(Q => PHYS.qedInv(Q), LQ0, lz, 'em');
      curve(Q => { const g = PHYS.gauge(Q); return (5 / 3) * g[0] + g[1]; }, lz, LQ1, 'em');
      curve(Q => PHYS.gauge(Q)[0], lz, LQ1, 'g1'); curve(Q => PHYS.gauge(Q)[1], lz, LQ1, 'g2');
      curve(Q => PHYS.asInvLow(Q), 0, lz, 'g3'); curve(Q => PHYS.gauge(Q)[2], lz, LQ1, 'g3');
      const lab = (t, x, y, cls) => { el('text', { x, y, class: 'cl ' + cls }, rs).textContent = t; };
      lab('1/α (electromagnetism)', px(-3.6), py(121), 'em'); lab('1/α₁ hypercharge', px(13.2), py(41), 'g1'); lab('1/α₂ weak', px(13.2), py(53), 'g2'); lab('1/αs strong', px(2.2), py(14), 'g3');
      el('line', { x1: px(lz), x2: px(lz), y1: Y1, y2: Y0, class: 'mz' }, rs);
      el('text', { x: px(lz) + 4, y: Y0 - 6, class: 'ax' }, rs).textContent = 'm_Z: scheme change';
      state.cur = el('line', { y1: Y1, y2: Y0, class: 'cur' }, rs);
      state.dots = ['em', 'g1', 'g2', 'g3'].map(c => el('circle', { r: 5, class: 'dot ' + c }, rs));
    })();

    function conds() {
      state.Q = Math.pow(10, +qS.value); state.T = Math.pow(10, +tS.value); state.d = Math.pow(10, +dS.value);
      const r = PHYS.at(state.Q), lq = +qS.value;
      cp.querySelector('#ncm-qv').textContent = energyName(state.Q);
      state.cur.setAttribute('x1', px(lq)); state.cur.setAttribute('x2', px(lq));
      const vals = [r.alphaInv, r.inv ? r.inv[0] : NaN, r.inv ? r.inv[1] : NaN, r.asInv];
      state.dots.forEach((d, i) => { const ok = isFinite(vals[i]); d.style.display = ok ? '' : 'none'; if (ok) { d.setAttribute('cx', px(lq)); d.setAttribute('cy', py(vals[i])); } });
      let read = `<span><b>1/α</b> = ${r.alphaInv.toFixed(3)}</span><span><b>αs</b> = ${isFinite(r.asInv) ? (1 / r.asInv).toFixed(4) : 'confined (below 1 GeV)'}</span><span><b>sin²θ</b> = ${r.sin2 == null ? '0.23122 (held below m_Z)' : r.sin2.toFixed(4)}</span><span><b>αG</b> = ${sci(r.aG, 2)}</span>`;
      if (r.gap != null) read += `<span><b>spread of the three forces</b> = ${r.gap.toFixed(2)}</span>`;
      let note = '';
      if (state.Q < 0.000511) note = 'Everyday energies: 1/α is the famous 137.036. Nothing has started to change yet.';
      else if (state.Q < PHYS.mZ) note = 'Above the electron mass, virtual electron pairs stop screening the charge as fully, so α grows and 1/α falls.';
      else if (state.Q < 1e13) note = 'Above the Z boson, the electromagnetic and weak forces are one electroweak force. The map now uses the MS-bar scheme, which is why 1/α steps from 128.4 to 128.0 at m_Z.';
      else if (state.Q < 1e18) note = `The three forces come closest near 10^${D.constants.running.closest_log10Q.toFixed(1)} GeV, but stay ${D.constants.running.closest_gap.toFixed(2)} apart in 1/α. In the plain Standard Model they never meet at one point.`;
      else note = 'Near the Planck energy (1.22 × 10¹⁹ GeV), gravity becomes as strong as the other forces and none of these formulas can be trusted.';
      cp.querySelector('#ncm-read').innerHTML = read + `<p class="ncm-small">${note}</p>`;
      const t = PHYS.thermal(state.T, th);
      cp.querySelector('#ncm-tv').textContent = (state.T < 100 ? state.T.toPrecision(3) : Math.round(state.T)) + ' K';
      cp.querySelector('#ncm-tr').innerHTML = `Light given off: <b>${sci(t.P, 3)} W/m²</b> (σT⁴). Photons: <b>${sci(t.n, 3)} per cm³</b> ((2ζ(3)/π²)(kT/ħc)³).`;
      cp.querySelector('#ncm-dv').textContent = lenName(state.d);
      const P = PHYS.casimir(state.d, th);
      cp.querySelector('#ncm-dr').innerHTML = `Pull: <b>${sci(P, 3)} Pa</b> (π²ħc/240d⁴), ${P > 101325 ? 'more than' : 'or ' + sci(P / 101325, 2) + ' of'} the air pressure around you.`;
      // values on the map
      const show = { alpha: r.alphaInv.toFixed(3), as: isFinite(r.asInv) ? (1 / r.asInv).toFixed(3) : '—', sin2: r.sin2 == null ? '0.2312' : r.sin2.toFixed(4), aG: sci(r.aG, 1),
        sigma: sci(t.P, 2) + ' W/m²', ngamma: sci(t.n, 2) + '/cm³', casimir: sci(P, 2) + ' Pa',
        energy: energyName(state.Q), temp: (state.T < 100 ? state.T.toPrecision(3) : Math.round(state.T)) + ' K', plates: lenName(state.d) };
      D.nodes.forEach(n => { n.v.textContent = show[n.id] || ''; });
      place();
      if (state.sel && state.sel.node && condNow(state.sel.node)) { const p = panel.querySelector('.ncm-cond'); if (p) p.firstChild.textContent = condNow(state.sel.node) + ' '; }
    }

    conds(); apply();
    const start0 = location.hash.slice(1);
    if (byId[start0]) { select({ node: byId[start0] }); } else select(null);
    requestAnimationFrame(place);
  }
})();
