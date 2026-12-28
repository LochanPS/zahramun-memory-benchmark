#!/bin/sh
# Builds paper/arxiv/main.pdf and the upload file arxiv_upload.tar.gz. Needs a LaTeX installation.
set -e; cd "$(dirname "$0")"
cp figure1.png arxiv/; cd arxiv
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null; bibtex main >/dev/null; pdflatex -interaction=nonstopmode main >/dev/null; pdflatex -interaction=nonstopmode main >/dev/null
grep -E "undefined|Overfull" main.log || true
if grep -v newcommand main.tex | grep -q '\\pending'; then echo "NOT READY: pending parts remain"; else tar czf ../arxiv_upload.tar.gz main.tex main.bbl refs.bib figure1.png; echo "ready: paper/arxiv_upload.tar.gz"; fi
rm -f main.aux main.log main.out main.blg
