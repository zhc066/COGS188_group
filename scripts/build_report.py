"""Build the final report so that the notebook, the tables, the figures, and the PDF cannot drift apart.

    python scripts/build_report.py            # notebook text -> run notebook -> PDF
    python scripts/build_report.py --no-pdf   # stop after running the notebook

1. The prose lives in report/FinalProject_Chen_Wang_Merino.tex. Each chunk of it becomes a Markdown cell.
2. The code lives in report/analysis_cells.py. A "%% nb:code name" line in the LaTeX source places a cell.
3. Running the notebook writes report/tables/*.tex and report/figures/*, which the LaTeX source inputs.
4. Tectonic typesets output/pdf/FinalProject_Chen_Wang_Merino.pdf.

The notebook is replaced only after it has run without errors, so a failed check leaves the last good
notebook in place.
"""

import argparse
import os
import re
import shutil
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


def check_float_order(tex, code, used):
    """Table and figure numbers in the text follow the order of the LaTeX inputs, and the captions follow
    the order of the show_table and show_figure calls. Stop if the two orders differ."""
    for kind, call in (("tables", r"(?<!def )show_table\("), ("figures", r"(?<!def )show_figure\(")):
        inputs = re.findall(rf"\\input\{{{kind}/([\w-]+)\}}", tex)
        calls = []
        for name in used:
            for part in re.split(call, code[name])[1:]:
                quoted = [q for q in re.findall(r'"([\w-]+)"', part) if q in inputs]
                calls.append(quoted[0] if quoted else part[:40])
        if calls != inputs:
            raise SystemExit(f"{kind}: the LaTeX inputs {inputs} do not match the notebook's order {calls}")
        stale = {f.stem for f in (ROOT / "report" / kind).glob("*.tex")} - set(inputs)
        if stale:
            raise SystemExit(f"report/{kind} holds files that the report no longer uses: {sorted(stale)}")


def build_notebook(target):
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
    check_float_order(tex, code, used)
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    nbformat.write(notebook, target)
    print(f"assembled {len(cells)} cells")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true", help="skip Tectonic")
    args = ap.parse_args()
    for tool in ["pandoc"] + ([] if args.no_pdf else ["tectonic"]):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} is not installed or not on PATH (see README.md, Reproduce)")
    draft = ROOT / f".{NAME}.build.ipynb"
    try:
        build_notebook(draft)
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        str(draft)], cwd=ROOT, check=True)
        os.replace(draft, NOTEBOOK)
        print(f"wrote {NOTEBOOK.name}")
    finally:
        draft.unlink(missing_ok=True)
    if not args.no_pdf:
        env = dict(os.environ)
        stamp = subprocess.run(["git", "log", "-1", "--format=%ct"], cwd=ROOT, capture_output=True, text=True)
        if stamp.returncode == 0 and stamp.stdout.strip():
            env.setdefault("SOURCE_DATE_EPOCH", stamp.stdout.strip())  # same commit, same PDF date
        subprocess.run(["tectonic", "--outdir", "output/pdf", f"report/{NAME}.tex"], cwd=ROOT, check=True, env=env)
