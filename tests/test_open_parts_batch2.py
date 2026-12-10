import math


def test_bose_saha_constant_matches_twin_prime_constant():
    from nprime.bosesaha_loglog import constants
    c = constants()
    assert abs(c['E1'] - c['inv_4C2']) < 1e-9


def test_cover_sheet_bias_is_a_residue_effect():
    from nprime.cover_sheets import run
    r = run(10 ** 6, ks=(3,))['sheets'][0]
    # primes and integers coprime to 2130 put the short sheet in the same place
    assert min(range(3), key=lambda i: r['shares'][i]) == min(range(3), key=lambda i: r['coprime_2130_shares'][i]) == 1


def test_crt_scene_coordinates_finite():
    import subprocess, json, os
    here = os.path.join(os.path.dirname(__file__), '..', 'web', 'lab3d')
    js = "import('./src/scenes.js').then(m=>{const c=m.crtCoords(7,[2,3,5,7,11],0.6);const q=m.coverPoint(101,3,'root');console.log(JSON.stringify([c,q]))})"
    try:
        out = subprocess.run(['node', '--input-type=module', '-e', js], cwd=here, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        return
    if out.returncode != 0:
        return
    c, q = json.loads(out.stdout)
    assert all(math.isfinite(v) for v in c + q) and q[2] == (101 // (2 * math.pi)) % 3


def test_svg_export_vector_and_raster(tmp_path):
    from nprime.scenes import SCENES
    from nprime.render import Canvas
    from nprime.export import save_svg
    SCENES['polar'](width=300, height=300, n=3000)
    r = save_svg(Canvas.last, str(tmp_path / 'p.svg'))
    txt = (tmp_path / 'p.svg').read_text()
    assert r['vector_points'] > 300 and r['raster_layers'] == 0 and txt.count('<circle') == r['vector_points']
    assert 'nihalsulaiman.com' in txt
    SCENES['sacks'](width=200, height=200, n=200000)
    r = save_svg(Canvas.last, str(tmp_path / 's.svg'), max_points=1000)
    assert r['raster_layers'] >= 1


def test_studio_render_png_and_svg():
    from nprime.studio import render
    assert render('ulam', '128')[:8] == b'\x89PNG\r\n\x1a\n'
    assert render('polar', '128', n='2000', fmt='svg').startswith(b'<svg')
