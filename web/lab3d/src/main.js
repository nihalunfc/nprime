// N Prime 3D lab: shared viewer. Each scene supplies params, layers and a build(view) that
// recomputes its geometry for what the camera currently sees (level of detail), so zooming in
// shows exact objects instead of enlarged pixels.
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { SCENES } from './scenes.js';
import { SEEING } from './seeing.js';
Object.assign(SCENES, SEEING);

const CSS = `
html,body{margin:0;height:100%;background:#07090d;color:#e8e8ec;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;overflow:hidden}
#c{position:fixed;inset:0}
#panel{position:fixed;top:12px;left:12px;bottom:12px;width:330px;overflow:auto;background:rgba(14,17,24,.88);backdrop-filter:blur(6px);border:1px solid #232838;border-radius:12px;padding:14px 16px;z-index:2}
#panel.closed{bottom:auto;width:auto}
#panel.closed .body{display:none}
#panel h1{font-size:17px;margin:0 0 2px}
#panel .eb{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:#8d93a8;margin:0}
#panel a{color:#7fb2ff}
#panel p{margin:6px 0;color:#c9ccd6}
#panel .sec{border-top:1px solid #232838;margin-top:10px;padding-top:8px}
#panel h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#8d93a8;margin:0 0 6px}
#panel label{display:block;margin:6px 0 2px;color:#c9ccd6;font-size:13px}
#panel input[type=range]{width:100%}
#panel select,#panel input[type=number]{width:100%;background:#0d1018;color:#e8e8ec;border:1px solid #2c3346;border-radius:6px;padding:4px}
#panel .row{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
#panel button{background:#1b2133;color:#e8e8ec;border:1px solid #2f3852;border-radius:7px;padding:5px 9px;cursor:pointer;font-size:12.5px}
#panel button:hover{background:#25304a}
#panel .lay{display:flex;align-items:center;gap:7px;margin:4px 0;font-size:13px}
#panel .sw{width:12px;height:12px;border-radius:3px;display:inline-block;flex:none}
#panel .v{float:right;color:#8d93a8;font-variant-numeric:tabular-nums}
#status{font-size:12px;color:#9aa0b4;font-variant-numeric:tabular-nums;white-space:pre-line}
#tip{position:fixed;pointer-events:none;background:rgba(10,12,18,.92);border:1px solid #2f3852;border-radius:6px;padding:4px 7px;font-size:12px;display:none;z-index:3;white-space:pre}
#wm{position:fixed;right:10px;bottom:8px;font-size:11px;color:rgba(255,255,255,.28);z-index:1;pointer-events:none}
#busy{position:fixed;top:12px;right:12px;background:#1b2133;border:1px solid #2f3852;border-radius:7px;padding:4px 9px;font-size:12px;display:none;z-index:3}
.findings li{margin:3px 0;color:#c9ccd6}
.findings{padding-left:18px;margin:4px 0}
@media (max-width:700px){#panel{width:auto;right:12px;bottom:auto;max-height:46vh}}
`;

function el(tag, attrs = {}, html = '') { const e = document.createElement(tag); Object.assign(e, attrs); if (html) e.innerHTML = html; return e; }

// Round, depth-tested point sprites with a world-space size and a minimum pixel size, so dense
// clouds stay readable far away and resolve into separate dots when you zoom in.
export function pointsMaterial({ size = 1, minPx = 1.6, opacity = 1, additive = false } = {}) {
  return new THREE.ShaderMaterial({
    uniforms: { uSize: { value: size }, uScale: { value: 1 }, uMin: { value: minPx }, uOpacity: { value: opacity } },
    // the logdepthbuf chunks keep points depth-consistent with meshes and lines (the renderer uses a
    // logarithmic depth buffer so surfaces far apart in scale still sort correctly)
    vertexShader: `#include <common>
      #include <logdepthbuf_pars_vertex>
      attribute vec3 color; varying vec3 vC; uniform float uSize, uScale, uMin;
      void main(){ vC=color; vec4 mvPosition=modelViewMatrix*vec4(position,1.0); gl_Position=projectionMatrix*mvPosition;
      gl_PointSize=max(uMin, uSize*uScale/-mvPosition.z);
      #include <logdepthbuf_vertex>
      }`,
    fragmentShader: `#include <common>
      #include <logdepthbuf_pars_fragment>
      varying vec3 vC; uniform float uOpacity; void main(){
      #include <logdepthbuf_fragment>
      vec2 d=gl_PointCoord-0.5; float r=dot(d,d);
      if(r>0.25) discard; float sh=1.0-0.55*r*4.0; gl_FragColor=vec4(vC*sh, uOpacity); }`,
    transparent: opacity < 1 || additive, depthWrite: !(opacity < 1 || additive),
    blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
  });
}

function start() {
  const id = document.body.dataset.scene;
  const def = SCENES[id];
  if (!def) { document.body.textContent = 'Unknown scene ' + id; return; }
  document.head.appendChild(el('style', {}, CSS));
  document.title = def.title + ' · N Prime 3D lab';

  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, logarithmicDepthBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.domElement.id = 'c';
  document.body.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07090d);
  const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.01, 1e7);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.zoomToCursor = true; controls.screenSpacePanning = true;
  controls.minDistance = 0.05; controls.maxDistance = 1e6;
  scene.add(new THREE.AmbientLight(0xffffff, 0.55));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(1, 2, 3); scene.add(sun);
  const sun2 = new THREE.DirectionalLight(0x8899ff, 0.5); sun2.position.set(-2, -1, -1); scene.add(sun2);

  // ---------- panel ----------
  const P = el('div', { id: 'panel' });
  P.appendChild(el('p', { className: 'eb' }, def.back ? `<a href="${def.back[0]}">${def.back[1]}</a> · <a href="/n-prime/3d/">3D lab</a> · <a href="/n-prime/">N Prime</a>` : '<a href="/n-prime/3d/">N Prime 3D lab</a> · <a href="/n-prime/">N Prime</a>'));
  const head = el('div'); head.style.display = 'flex'; head.style.justifyContent = 'space-between'; head.style.gap = '8px';
  head.appendChild(el('h1', {}, def.title));
  const tog = el('button', {}, 'Hide'); head.appendChild(tog);
  P.appendChild(head);
  const body = el('div', { className: 'body' }); P.appendChild(body);
  tog.onclick = () => { P.classList.toggle('closed'); tog.textContent = P.classList.contains('closed') ? 'Show' : 'Hide'; };
  body.appendChild(el('p', {}, def.blurb));
  const stat = el('div', { id: 'status' }, '');
  const busy = el('div', { id: 'busy' }, 'computing…');
  document.body.append(P, busy, el('div', { id: 'wm' }, 'N Prime · nihalsulaiman.com'));
  const tip = el('div', { id: 'tip' }); document.body.appendChild(tip);

  // params (read from the URL hash so a view can be shared)
  const hash = new URLSearchParams(location.hash.slice(1));
  const params = {};
  const ps = el('div', { className: 'sec' }); ps.appendChild(el('h2', {}, 'Controls'));
  for (const p of def.params) {
    let v = hash.has(p.id) ? (p.type === 'select' ? hash.get(p.id) : p.type === 'check' ? hash.get(p.id) === '1' : Number(hash.get(p.id))) : p.value;
    params[p.id] = v;
    if (p.type === 'check') {
      const w = el('label', { className: 'lay' }); const c = el('input', { type: 'checkbox', checked: v });
      c.onchange = () => { params[p.id] = c.checked; changed(p); }; w.append(c, document.createTextNode(p.label)); ps.appendChild(w); continue;
    }
    const lab = el('label', {}, p.label + ' <span class="v"></span>'); const vs = lab.querySelector('.v');
    ps.appendChild(lab);
    let input;
    if (p.type === 'select') {
      input = el('select'); for (const [val, txt] of p.options) input.appendChild(el('option', { value: val }, txt));
      input.value = v; input.onchange = () => { params[p.id] = input.value; changed(p); };
    } else {
      input = el('input', { type: 'range', min: p.min, max: p.max, step: p.step || 1, value: p.log ? Math.log10(v) : v });
      const show = () => { vs.textContent = p.fmt ? p.fmt(params[p.id]) : params[p.id].toLocaleString(); };
      input.oninput = () => { params[p.id] = p.log ? Math.round(10 ** Number(input.value)) : Number(input.value); show(); };
      input.onchange = () => changed(p);
      show();
    }
    ps.appendChild(input);
    if (p.help) ps.appendChild(el('p', { style: 'font-size:12px;color:#8d93a8;margin:2px 0 4px' }, p.help));
  }
  body.appendChild(ps);

  // layers
  const layers = {};
  const ls = el('div', { className: 'sec' }); ls.appendChild(el('h2', {}, 'Layers'));
  for (const L of def.layers) {
    const g = new THREE.Group(); g.name = L.id; g.visible = hash.has('L' + L.id) ? hash.get('L' + L.id) === '1' : L.on !== false; scene.add(g); layers[L.id] = g;
    const w = el('label', { className: 'lay' }); const c = el('input', { type: 'checkbox', checked: g.visible });
    c.onchange = () => { g.visible = c.checked; writeHash(); };
    w.append(c, el('span', { className: 'sw', style: `background:${L.color}` }), document.createTextNode(L.label)); ls.appendChild(w);
  }
  body.appendChild(ls);

  const vsec = el('div', { className: 'sec' }); vsec.appendChild(el('h2', {}, 'View'));
  const auto = el('input', { type: 'checkbox', checked: true });
  const al = el('label', { className: 'lay' }); al.append(auto, document.createTextNode('Recompute detail when I zoom or pan'));
  vsec.appendChild(al);
  const row = el('div', { className: 'row' });
  const bR = el('button', {}, 'Recompute now'), bH = el('button', {}, 'Reset view'), bP = el('button', {}, 'Save PNG'), bS = el('button', {}, 'Copy link'), bA = el('button', {}, 'Spin');
  row.append(bR, bH, bA, bP, bS);
  // camera angle sliders: azimuth = compass direction the camera looks from, elevation = height above the ground plane
  const angIn = {}, angOut = {};
  for (const [k, lab, lo, hi] of [['az', 'Camera azimuth', -180, 180], ['el', 'Camera elevation', -89, 89.9]]) {
    const l = el('label', {}, lab + ' <span class="v"></span>'); angOut[k] = l.querySelector('.v');
    const i = el('input', { type: 'range', min: lo, max: hi, step: 0.1, value: 0 }); angIn[k] = i;
    i.oninput = () => setAngles(Number(angIn.az.value), Number(angIn.el.value));
    i.onchange = () => { if (auto.checked) build('view'); };
    vsec.append(l, i);
  }
  vsec.append(row, stat); body.appendChild(vsec);
  if (def.findings) { const f = el('div', { className: 'sec' }); f.appendChild(el('h2', {}, 'What it shows')); f.appendChild(el('ul', { className: 'findings' }, def.findings.map((x) => `<li>${x}</li>`).join(''))); body.appendChild(f); }
  body.appendChild(el('p', { style: 'font-size:12px;color:#8d93a8;margin-top:10px' }, 'Drag to orbit, right-drag or two fingers to pan, scroll or pinch to zoom toward the cursor. Hover a point to read it. Everything is computed in your browser. Code: <a href="https://github.com/nihalunfc/nprime/tree/main/web/lab3d">MIT on GitHub</a>. Images CC BY 4.0, credit N Prime, nihalsulaiman.com.'));

  // ---------- context for scenes ----------
  const ctx = {
    THREE, scene, camera, controls, layers, params, renderer,
    clear(id) { const g = layers[id]; while (g.children.length) { const o = g.children.pop(); o.geometry?.dispose(); o.material?.map?.dispose?.(); o.material?.dispose?.(); } },
    points(id, pos, col, opt = {}) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos instanceof Float32Array ? pos : new Float32Array(pos), 3));
      geo.setAttribute('color', new THREE.BufferAttribute(col instanceof Float32Array ? col : new Float32Array(col), 3));
      geo.computeBoundingSphere();
      const pts = new THREE.Points(geo, pointsMaterial(opt));
      pts.userData.label = opt.label; pts.userData.worldSize = opt.size || 1;
      if (opt.order != null) pts.renderOrder = opt.order;
      layers[id].add(pts); return pts;
    },
    lines(id, pos, color, opt = {}) {
      const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
      let mat;
      if (Array.isArray(color)) { geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(color), 3)); mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: opt.opacity < 1, opacity: opt.opacity ?? 1 }); }
      else mat = new THREE.LineBasicMaterial({ color, transparent: opt.opacity < 1, opacity: opt.opacity ?? 1, depthWrite: !(opt.opacity < 1) });
      const L = new (opt.segments ? THREE.LineSegments : THREE.Line)(geo, mat); if (opt.order != null) L.renderOrder = opt.order; layers[id].add(L); return L;
    },
    mesh(id, geo, mat, order) { const m = new THREE.Mesh(geo, mat); if (order != null) m.renderOrder = order; layers[id].add(m); return m; },
    view() {
      const t = controls.target.clone(); const d = camera.position.distanceTo(t);
      const h = 2 * d * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      return { target: t, dist: d, halfH: h / 2, halfW: h * camera.aspect / 2, radius: Math.hypot(h / 2, h * camera.aspect / 2) };
    },
    status(s) { stat.textContent = s; },
  };

  let building = false, pending = null;
  async function build(reason) {
    if (def.static && reason === 'view') return;
    if (building) { pending = reason; return; }
    building = true; busy.style.display = 'block';
    await new Promise((r) => setTimeout(r, 16));
    const t0 = performance.now();
    try { const s = await def.build(ctx, ctx.view(), reason); ctx.status((s || '') + `\ncomputed in ${(performance.now() - t0).toFixed(0)} ms`); }
    catch (e) { ctx.status('error: ' + e.message); console.error(e); }
    busy.style.display = 'none'; building = false;
    if (pending) { const r = pending; pending = null; build(r); }
  }
  function writeHash() {
    const h = new URLSearchParams();
    for (const p of def.params) h.set(p.id, p.type === 'check' ? (params[p.id] ? '1' : '0') : params[p.id]);
    for (const L of def.layers) h.set('L' + L.id, layers[L.id].visible ? '1' : '0');
    h.set('cam', [...camera.position.toArray(), ...controls.target.toArray()].map((x) => +x.toPrecision(6)).join(','));
    history.replaceState(null, '', '#' + h.toString());
  }
  function changed(p) { writeHash(); if (p.camera) resetView(); build('params'); }
  function setAngles(az, el) {
    const d = camera.position.distanceTo(controls.target), a = THREE.MathUtils.degToRad(az), e = THREE.MathUtils.degToRad(el);
    camera.position.set(controls.target.x + d * Math.cos(e) * Math.sin(a), controls.target.y + d * Math.sin(e), controls.target.z + d * Math.cos(e) * Math.cos(a));
    controls.update(); showAngles();
  }
  function showAngles() {
    const o = camera.position.clone().sub(controls.target), d = o.length() || 1;
    const az = THREE.MathUtils.radToDeg(Math.atan2(o.x, o.z)), elv = THREE.MathUtils.radToDeg(Math.asin(Math.max(-1, Math.min(1, o.y / d))));
    if (document.activeElement !== angIn.az) angIn.az.value = az.toFixed(1);
    if (document.activeElement !== angIn.el) angIn.el.value = elv.toFixed(1);
    angOut.az.textContent = az.toFixed(1) + '°'; angOut.el.textContent = elv.toFixed(1) + '°';
  }
  controls.addEventListener('change', showAngles);
  function resetView() { const c = def.camera(params); camera.position.set(...c.pos); controls.target.set(...(c.target || [0, 0, 0])); camera.up.set(...(c.up || [0, 1, 0])); controls.update(); }
  bH.onclick = () => { resetView(); build('reset'); };
  bR.onclick = () => build('manual');
  bA.onclick = () => { controls.autoRotate = !controls.autoRotate; bA.textContent = controls.autoRotate ? 'Stop' : 'Spin'; };
  bS.onclick = () => { writeHash(); navigator.clipboard?.writeText(location.href); bS.textContent = 'Copied'; setTimeout(() => (bS.textContent = 'Copy link'), 1200); };
  bP.onclick = () => {
    renderer.render(scene, camera);
    const src = renderer.domElement, c = document.createElement('canvas'); c.width = src.width; c.height = src.height;
    const g = c.getContext('2d'); g.drawImage(src, 0, 0);
    const fs = Math.max(12, Math.round(c.height * 0.015)); g.font = `${fs}px system-ui,sans-serif`; g.fillStyle = 'rgba(255,255,255,0.22)'; g.textAlign = 'right';
    g.fillText('N Prime · nihalsulaiman.com', c.width - fs, c.height - fs);
    const a = document.createElement('a'); a.download = `nprime-3d-${id}.png`; a.href = c.toDataURL('image/png'); a.click();
  };

  // refine when the camera settles
  let tmr = null;
  controls.addEventListener('end', () => { if (!auto.checked) return; clearTimeout(tmr); tmr = setTimeout(() => build('view'), 250); });
  renderer.domElement.addEventListener('wheel', () => { if (!auto.checked) return; clearTimeout(tmr); tmr = setTimeout(() => build('view'), 400); }, { passive: true });

  // hover picking
  const ray = new THREE.Raycaster(); const mouse = new THREE.Vector2(); let lastMove = 0;
  renderer.domElement.addEventListener('pointermove', (e) => {
    const now = performance.now(); if (now - lastMove < 40) return; lastMove = now;
    mouse.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const v = ctx.view(); ray.params.Points.threshold = v.halfH * 0.012;
    const objs = []; for (const g of Object.values(layers)) if (g.visible) for (const o of g.children) if (o.isPoints && o.userData.label) objs.push(o);
    const hit = ray.intersectObjects(objs, false)[0];
    if (hit) { tip.style.display = 'block'; tip.textContent = hit.object.userData.label(hit.index); tip.style.left = e.clientX + 14 + 'px'; tip.style.top = e.clientY + 10 + 'px'; }
    else tip.style.display = 'none';
  });

  // keep the scene centred in the space the panel leaves free (wide screens only)
  function frame() {
    camera.aspect = innerWidth / innerHeight;
    const shift = innerWidth > 900 && !P.classList.contains('closed') ? -(P.offsetWidth + 12) / 2 : 0;
    if (shift) camera.setViewOffset(innerWidth, innerHeight, shift, 0, innerWidth, innerHeight); else camera.clearViewOffset();
    camera.updateProjectionMatrix();
  }
  addEventListener('resize', () => { frame(); renderer.setSize(innerWidth, innerHeight); });
  tog.addEventListener('click', frame);
  frame();
  const scaleV = new THREE.Vector2();
  function loop() {
    requestAnimationFrame(loop); controls.update();
    renderer.getDrawingBufferSize(scaleV);
    const s = scaleV.y / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    scene.traverse((o) => { if (o.isPoints && o.material.uniforms) o.material.uniforms.uScale.value = s; });
    renderer.render(scene, camera);
  }
  def.init?.(ctx);
  resetView();
  if (hash.has('cam')) { const c = hash.get('cam').split(',').map(Number); if (c.length === 6 && c.every(Number.isFinite)) { camera.position.set(c[0], c[1], c[2]); controls.target.set(c[3], c[4], c[5]); controls.update(); } }
  showAngles();
  build('init');
  loop();
}

start();
