"""Export the diagrams.net figures to SVG, PDF_TEX, and a typeset vector PDF.

Steps: diagrams.net CLI -> SVG with a fixed page box -> Inkscape PDF + PDF_TEX ->
LaTeX wrapper that typesets the labels and returns a text-selectable PDF.
Tool locations can be overridden with DRAWIO_EXE, INKSCAPE_EXE, and PDFLATEX_EXE.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent / "diagrams"
DRAWIO = os.environ.get("DRAWIO_EXE", str(Path.home() / "AppData/Local/Programs/draw.io/draw.io.exe"))
INKSCAPE = os.environ.get("INKSCAPE_EXE", r"C:\Program Files\Inkscape\bin\inkscape.exe")
PDFLATEX = os.environ.get("PDFLATEX_EXE", "pdflatex")
PAGE = {"batched_workflow": (940, 318, (230, 10, 470)), "research_roadmap": (790, 330, (15, 8, 240))}
WRAPPER = r"""\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{graphicx,xcolor}
\renewcommand{\familydefault}{\sfdefault}
\begin{document}
\fontsize{8.6}{10.4}\selectfont
\def\svgwidth{%s}
\input{%s-tex.pdf_tex}
\end{document}
"""


def fix_page(svg: Path, width: int, height: int, anchor: tuple[int, int, int]) -> None:
    text = svg.read_text(encoding="utf-8")
    left, top, panel_width = anchor
    first = re.search(rf'<rect x="([-\d.]+)" y="([-\d.]+)" width="{panel_width}"', text)
    dx, dy = float(first.group(1)) - left, float(first.group(2)) - top
    text = re.sub(r'width="[\d.]+px" height="[\d.]+px" viewBox="[^"]+"',
                  f'width="{width}px" height="{height}px" viewBox="{dx:g} {dy:g} {width} {height}"', text, count=1)
    text = re.sub(r' style="[^"]*light-dark[^"]*"', "", text)
    svg.write_text(text, encoding="utf-8")


def export(name: str) -> None:
    drawio, svg = HERE / f"{name}.drawio", HERE / f"{name}.svg"
    subprocess.run([DRAWIO, "-x", "-f", "svg", "-o", str(svg), str(drawio)], check=True)
    fix_page(svg, *PAGE[name])
    subprocess.run([INKSCAPE, str(svg), "--export-type=pdf", "--export-area-page", "--export-latex",
                    f"--export-filename={HERE / (name + '-tex.pdf')}"], check=True)
    wrapper = HERE / f"{name}_typeset.tex"
    wrapper.write_text(WRAPPER % ("417bp", name), encoding="utf-8")
    subprocess.run([PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", wrapper.name], cwd=HERE, check=True,
                   stdout=subprocess.DEVNULL)
    shutil.copyfile(HERE / f"{name}_typeset.pdf", HERE / f"{name}.pdf")
    for suffix in (".aux", ".log"):
        (HERE / f"{name}_typeset{suffix}").unlink(missing_ok=True)
    print(f"Exported {name}: SVG, PDF_TEX, and typeset PDF")


if __name__ == "__main__":
    for diagram in PAGE:
        export(diagram)
