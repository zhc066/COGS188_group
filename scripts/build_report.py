"""Build the final report so that the notebook, the tables, the figures, and the PDF cannot drift apart.

    python scripts/build_report.py            # notebook text -> run notebook -> PDF
    python scripts/build_report.py --no-pdf   # stop after running the notebook

1. The prose lives in report/FinalProject_Chen_Wang_Merino.tex. Each chunk of it becomes a Markdown cell.
2. The code lives in report/analysis_cells.py. A "%% nb:code name" line in the LaTeX source places a cell.
3. Running the notebook writes report/tables/*.tex and report/figures/*, which the LaTeX source inputs.
4. Tectonic typesets output/pdf/FinalProject_Chen_Wang_Merino.pdf.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NAME = "FinalProject_Chen_Wang_Merino"
TEX = ROOT / "report" / f"{NAME}.tex"
CELLS = ROOT / "report" / "analysis_cells.py"
NOTEBOOK = ROOT / f"{NAME}.ipynb"
DROP = re.compile(r"\\(FloatBarrier|clearpage|pagebreak(\[\d\])?|input\{[^}]*\}|label\{[^}]*\}"
                  r"|phantomsection|pdfbookmark\[\d\]\{[^}]*\}\{[^}]*\}|markboth\{[^}]*\}\{[^}]*\})")


def code_cells():
    cells, name, lines = {}, None, []
    for line in CELLS.read_text().splitlines():
        if line.startswith("# %% "):
            if name:
                cells[name] = "\n".join(lines).strip()
            name, lines = line[5:].strip(), []
        elif name:
            lines.append(line)
    cells[name] = "\n".join(lines).strip()
    return cells


def pandoc(latex):
    out = subprocess.run(["pandoc", "-f", "latex", "-t", "gfm-tex_math_gfm+tex_math_dollars", "--wrap=none"],
                         input=latex, capture_output=True, text=True, check=True)
    return out.stdout.strip()


class Converter:
    """Turns chunks of the LaTeX body into Markdown with the notebook's linked footnote numbers."""

    def __init__(self, tex):
        self.keys = re.findall(r"\\bibitem\{(\w+)\}", tex)
        self.cited = set()
        self.floats = {}
        for kind, prefix in (("tables", "tab"), ("figures", "fig")):
            for n, name in enumerate(re.findall(rf"\\input\{{{kind}/([\w-]+)\}}", tex), start=1):
                self.floats[f"{prefix}:{name}"] = str(n)

    @staticmethod
    def anchor(key):
        return (key[:-4], key) if key.endswith("note") else (key, key + "note")

    def cite(self, match):
        links = []
        for key in match.group(1).split("ZZ"):
            name, note = self.anchor(key)
            first = "" if key in self.cited else f'<a name="{name}"></a>'
            self.cited.add(key)
            links.append(f"{first}[<sup>[{self.keys.index(key) + 1}]</sup>](#{note})")
        return "".join(links)

    def markdown(self, latex, raw):
        latex = DROP.sub("", latex)
        latex = re.sub(r"~?\\ref\{([\w:-]+)\}", lambda m: " " + self.floats[m.group(1)], latex)
        latex = re.sub(r"~?\\cite\{([\w,]+)\}", lambda m: "ZZCITE" + m.group(1).replace(",", "ZZ") + "ZZEND", latex)
        text = pandoc(latex)
        text = re.sub(r"^## ", "### ", text, flags=re.M)
        text = text.replace("# Group members", "## Group members")
        text = re.sub(r"ZZCITE(\w+?)ZZEND", self.cite, text)
        return "\n\n".join(raw + ([text] if text else []))

    def footnotes(self, bibliography):
        lines = ["# Footnotes", ""]
        for n, (key, entry) in enumerate(re.findall(r"\\bibitem\{(\w+)\}(.*?)(?=\\bibitem|\Z)", bibliography, re.S), 1):
            name, note = self.anchor(key)
            lines.append(f'<a name="{note}"></a>{n}.[^](#{name}): ' + " ".join(pandoc(entry).split()) + "<br>")
        return "\n".join(lines)


def build_notebook():
    tex = TEX.read_text()
    body = tex.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]
    convert, code = Converter(tex), code_cells()
    cells, chunk, raw, skipping, used = [], [], [], False, []

    def flush():
        text = convert.markdown("\n".join(chunk), raw)
        if text.strip():
            cells.append(new_markdown_cell(text, id=f"text-{len(cells):02d}"))
        chunk.clear()
        raw.clear()

    lines = iter(body.splitlines())
    for line in lines:
        if line.startswith("%% nb:skip-begin"):
            skipping = True
        elif line.startswith("%% nb:skip-end"):
            skipping = False
        elif skipping:
            continue
        elif line.startswith("%% nb:raw "):
            raw.append(line[10:])
        elif line.startswith("%% nb:code "):
            flush()
            name = line[11:].strip()
            used.append(name)
            cells.append(new_code_cell(code[name], id=f"code-{name}"))
        elif r"\begin{thebibliography}" in line:
            flush()
            entries = []
            for line in lines:
                if line.startswith(r"\end{thebibliography}"):
                    break
                entries.append(line)
            cells.append(new_markdown_cell(convert.footnotes("\n".join(entries)), id="text-footnotes"))
        else:
            if re.match(r"\\section\*?\{", line.lstrip()) or r"\section*{" in line:
                flush()
            chunk.append(line)
    flush()
    missing = set(code) - set(used)
    if missing:
        raise SystemExit(f"code cells without a marker in the LaTeX source: {sorted(missing)}")
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    nbformat.write(notebook, NOTEBOOK)
    print(f"wrote {NOTEBOOK.name}: {len(cells)} cells")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-execute", action="store_true", help="only rebuild the notebook text and code")
    ap.add_argument("--no-pdf", action="store_true", help="skip Tectonic")
    args = ap.parse_args()
    build_notebook()
    if not args.no_execute:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        str(NOTEBOOK)], cwd=ROOT, check=True)
    if not args.no_pdf and not args.no_execute:
        subprocess.run(["tectonic", "--outdir", "output/pdf", f"report/{NAME}.tex"], cwd=ROOT, check=True)
