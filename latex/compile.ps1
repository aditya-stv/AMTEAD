# Build latex/main.pdf (run from the latex folder): pdflatex, bibtex, pdflatex x2.
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
