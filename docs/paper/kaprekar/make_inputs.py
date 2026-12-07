"""Build selftable.tex and figs/ for the Kaprekar paper from an `nprime kaprekar --out DIR` run.

usage: python make_inputs.py DIR
"""
import json, os, shutil, sys

d = json.load(open(os.path.join(sys.argv[1], "results.json")))["results"]
here = os.path.dirname(os.path.abspath(__file__))
rows = []
for r in d["self_density"]["rows"]:
    b = r["base"]
    f = r["formula"]
    if b % 2 == 1 and b > 3:
        continue
    form = "--" if f is None else f"{f:.10f}"
    diff = "--" if f is None else f"{r['diff']:+.1e}"
    rows.append(f"{b} & {r['role']} & {r['density']:.10f} & {form} & {diff}\\\\")
open(os.path.join(here, "selftable.tex"), "w").write("\n".join(rows) + "\n")
os.makedirs(os.path.join(here, "figs"), exist_ok=True)
for f in ("k01_two_digit.jpg", "k02_artin.jpg", "k03_even_bases.jpg", "k06_atlas.jpg"):
    shutil.copy(os.path.join(sys.argv[1], f), os.path.join(here, "figs", f))
print("ok")
