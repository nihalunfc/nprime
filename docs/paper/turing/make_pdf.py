"""Typeset main.pdf without a TeX installation: pandoc (MathML) -> HTML -> Chromium print.

Usage (from this folder): python make_pdf.py
The arXiv source is main.tex (compile with pdflatex twice); this script only makes the reading copy.
"""
import os
import re
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CSS = """
body{font-family:"Latin Modern Roman","DejaVu Serif",Georgia,serif;margin:0;font-size:10.5pt;line-height:1.38;color:#111}
header{text-align:center;margin-bottom:1.2em} h1.title{font-size:16pt;line-height:1.25} p.author,p.date{margin:.2em 0}
h1{font-size:13pt;margin-top:1.2em} h2{font-size:11.5pt}
figure{text-align:center;margin:1em 0;break-inside:avoid} figure img{max-width:100%} figcaption{font-size:9.5pt}
table{border-collapse:collapse;margin:0.8em auto;font-size:9.5pt;break-inside:avoid} th,td{padding:2px 8px;border-bottom:1px solid #ccc}
.abstract{margin:0 2.5em;font-size:9.8pt} a{color:#1b3d7a;text-decoration:none}
math[display=block]{margin:.6em 0}
body{counter-reset:fig tab} figure{counter-increment:fig} figcaption::before{content:"Figure " counter(fig) ". ";font-weight:bold}
table{counter-increment:tab} table caption::before{content:"Table " counter(tab) ". ";font-weight:bold}
.watermark{position:fixed;bottom:-12mm;right:0;font-size:6pt;color:#999}
@page{size:A4;margin:22mm 22mm}
"""


def main():
    tex = open(os.path.join(HERE, "main.tex")).read()
    labels = re.findall(r"\\label\{(eq:[a-z]+)\}", tex)
    for i, lab in enumerate(labels, 1):
        tex = tex.replace(r"\label{%s}" % lab, r"\qquad(%d)" % i)
        tex = tex.replace(r"\eqref{%s}" % lab, "(%d)" % i)
    keys = re.findall(r"\\bibitem\{([^}]+)\}", tex)
    num = {k: i for i, k in enumerate(keys, 1)}
    tex = re.sub(r"\\cite\{([^}]+)\}", lambda m: "[" + ", ".join(str(num[k.strip()]) for k in m.group(1).split(",")) + "]", tex)
    for k in keys:
        tex = tex.replace(r"\bibitem{%s}" % k, "\n\n[%d] " % num[k])
    tex = tex.replace(r"\begin{thebibliography}{99}\small", r"\section*{References}").replace(r"\end{thebibliography}", "")
    tex = re.sub(r"\\paragraph\{([^}]*)\}", r"\\textbf{\1}", tex)
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "main.tex")
        open(src, "w").write(tex)
        css = os.path.join(td, "p.css")
        open(css, "w").write(CSS)
        html = os.path.join(td, "main.html")
        subprocess.run(["pandoc", src, "-s", "--mathml", "--number-sections", "-c", css, "-o", html], check=True)
        h = open(html).read().replace('src="figs/', 'src="file://%s/figs/' % HERE)
        open(html, "w").write(h)
        js = os.path.join(td, "print.cjs")
        open(js, "w").write(
            "const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();"
            "const p=await b.newPage();await p.goto('file://%s');await p.waitForTimeout(500);"
            "await p.pdf({path:'%s',format:'A4',printBackground:true,"
            "margin:{top:'20mm',bottom:'20mm',left:'20mm',right:'20mm'}});await b.close();})();"
            % (html, os.path.join(HERE, "main.pdf")))
        subprocess.run(["node", js], check=True)
    print("wrote", os.path.join(HERE, "main.pdf"))


if __name__ == "__main__":
    main()
