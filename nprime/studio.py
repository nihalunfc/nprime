"""Local web studio: pick a scene, size, theme and count in a browser page, see the picture, download PNG or SVG.

    nprime studio [--port 8765]      then open http://localhost:8765/

Everything runs on this computer with the same renderer as `nprime render`; nothing is sent anywhere.
Only the standard library is used for the server, and it listens on 127.0.0.1 only.
"""
from __future__ import annotations
import io, json, os, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>N Prime studio</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{margin:0;font:15px system-ui,sans-serif;background:#0b0d14;color:#e8e4d8;display:flex;min-height:100vh}
aside{width:280px;padding:18px;background:#141826;display:flex;flex-direction:column;gap:12px}
label{display:flex;flex-direction:column;gap:4px;font-size:13px;color:#aab}select,input,button{font:inherit;padding:6px;border-radius:6px;border:1px solid #334;background:#0b0d14;color:#e8e4d8}
button{cursor:pointer;background:#f2a600;color:#1b1300;border:0;font-weight:600}main{flex:1;display:flex;align-items:center;justify-content:center;padding:16px}
img{max-width:100%;max-height:92vh;box-shadow:0 0 30px #0008}#st{font-size:12px;color:#99a}</style></head><body>
<aside><b>N Prime studio</b>
<label>Scene<select id="scene"></select></label>
<label>Size (N or WxH)<input id="size" value="1600"></label>
<label>Theme<select id="theme"><option>night</option><option>paper</option><option>aurora</option></select></label>
<label>Count n (blank = scene default)<input id="n" placeholder="e.g. 1000000"></label>
<label><span><input type="checkbox" id="academic"> no visible mark (credit kept in the file)</span></label>
<button id="go">Render</button><button id="png">Download PNG</button><button id="svg">Download SVG</button>
<div id="st">Renders run on this computer.</div></aside><main><img id="out" alt=""></main>
<script>
const $=s=>document.querySelector(s);
fetch('/scenes').then(r=>r.json()).then(l=>{for(const s of l){const o=document.createElement('option');o.textContent=s;$('#scene').appendChild(o)}});
const q=(fmt)=>'/render?'+new URLSearchParams({scene:$('#scene').value,size:$('#size').value,theme:$('#theme').value,n:$('#n').value,academic:$('#academic').checked?1:0,fmt});
$('#go').onclick=()=>{$('#st').textContent='Rendering…';const t=performance.now();$('#out').onload=()=>$('#st').textContent=`Done in ${((performance.now()-t)/1000).toFixed(1)} s`;$('#out').onerror=()=>$('#st').textContent='Render failed (see the terminal).';$('#out').src=q('png')+'&t='+Date.now()};
const dl=(f)=>{const a=document.createElement('a');a.href=q(f);a.download=`nprime-${$('#scene').value}.${f}`;a.click()};
$('#png').onclick=()=>dl('png');$('#svg').onclick=()=>dl('svg');
</script></body></html>"""

_lock = threading.Lock()


def render(scene: str, size: str = "1600", theme: str = "night", n: str = "", academic: bool = False, fmt: str = "png") -> bytes:
    from .scenes import SCENES
    from .export import save_png, save_svg
    from .render import Canvas
    if scene not in SCENES:
        raise ValueError(f"unknown scene {scene!r}")
    if theme not in ("night", "paper", "aurora"):
        raise ValueError("unknown theme")
    W, H = (map(int, size.lower().split("x")) if "x" in size.lower() else (int(size), int(size)))
    if not (64 <= W <= 8192 and 64 <= H <= 8192):
        raise ValueError("size must be between 64 and 8192")
    kw = dict(width=W, height=H, theme=theme)
    if n.strip():
        kw["n"] = int(float(n))
    with _lock:   # Canvas.last is shared state
        img = SCENES[scene](**kw)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "out." + fmt)
            if fmt == "svg":
                save_svg(Canvas.last, p, academic=academic, meta={"Description": f"nprime studio {scene}"})
            else:
                save_png(img, p, academic=academic, meta={"Description": f"nprime studio {scene}"})
            return open(p, "rb").read()


class _H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if u.path == "/scenes":
            from .scenes import SCENES
            return self._send(200, json.dumps(sorted(SCENES)).encode(), "application/json")
        if u.path == "/render":
            a = {k: v[0] for k, v in parse_qs(u.query).items()}
            fmt = "svg" if a.get("fmt") == "svg" else "png"
            try:
                body = render(a.get("scene", "ulam"), a.get("size", "1600"), a.get("theme", "night"), a.get("n", ""),
                              a.get("academic") == "1", fmt)
            except Exception as e:  # report to the page and the terminal
                print("render failed:", e)
                return self._send(400, str(e).encode(), "text/plain; charset=utf-8")
            return self._send(200, body, "image/svg+xml" if fmt == "svg" else "image/png")
        self._send(404, b"not found", "text/plain")

    def log_message(self, *a):
        pass


def serve(port: int = 8765):
    srv = ThreadingHTTPServer(("127.0.0.1", port), _H)
    print(f"N Prime studio on http://localhost:{port}/  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return srv
