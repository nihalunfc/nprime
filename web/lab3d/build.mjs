// Build the 3D lab: one minified bundle plus one small HTML page per scene.
//   node build.mjs <outdir>     (default dist/)  -> <outdir>/lab3d.js, <outdir>/<scene>/index.html
import { build } from 'esbuild';
import { mkdirSync, writeFileSync } from 'node:fs';
import { ORDER, SCENES } from './src/scenes.js';
import { SEEING, SEEING_ORDER } from './src/seeing.js';
Object.assign(SCENES, SEEING);
const out = process.argv[2] || 'dist';
await build({ entryPoints: ['src/main.js'], bundle: true, minify: true, format: 'esm', outfile: `${out}/lab3d.js`, legalComments: 'none', target: 'es2020' });
const v = Date.now().toString(36);
for (const id of [...ORDER, ...SEEING_ORDER]) {
  const d = SCENES[id];
  mkdirSync(`${out}/${id}`, { recursive: true });
  writeFileSync(`${out}/${id}/index.html`, `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${d.title} · N Prime 3D lab · Nihal Sulaiman</title>
<meta name="description" content="${d.blurb.replace(/"/g, '&quot;').replace(/<[^>]+>/g, '')}">
<link rel="canonical" href="https://nihalsulaiman.com/n-prime/3d/${id}/">
</head><body data-scene="${id}"><noscript>This interactive 3D view needs JavaScript and WebGL.</noscript>
<script type="module" src="/n-prime/3d/lab3d.js?v=${v}"></script>
<script src="/assets/counter.js" defer></script>
</body></html>
`);
}
console.log('built', ORDER.length + SEEING_ORDER.length, 'scenes into', out);
