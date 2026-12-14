# Cureus Journal of Computer Science submission package

Cureus takes manuscripts through a web form, not as a PDF or LaTeX upload. This folder holds the same
paper as `latex/main.tex`, restructured to the journal's author guidelines.

| File | Use |
|---|---|
| `AMTEAD_Cureus_manuscript.docx` | Text for each form field, with tables, figure titles and legends, equations and references |
| `figures/Figure_NN_*.png` | The 11 figures to upload (PNG, at least 1,600 px wide, panes lettered) |
| `references.txt` | The 26 references in Cureus style, in order of first citation |
| `manuscript_src.txt` | Source text; edit this, not the Word file |
| `build.py` | Rebuilds everything above and checks it against the guidelines |

Rebuild from the repository root with `python cureus/build.py` (needs `python-docx`, `PyMuPDF`,
`Pillow` and `pdflatex`). Numbers are filled in from `latex/tables/numbers.tex`, so the text cannot
drift from the result files.
