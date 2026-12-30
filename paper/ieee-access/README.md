# IEEE Access manuscript

Source of the manuscript *Where, but Not How Many: What a Geometry-Only Policy Learns About Point-Guard Placement*
(D. Ševerdija, J. Maltar, J. Benić, D. Matijević) as submitted to IEEE Access on 2 December 2026.
The tag `ieee-access-submitted` marks this version.

| file | content |
|---|---|
| `paper.tex`, `references.bib` | LaTeX source and bibliography |
| `fig1.pdf` to `fig6.pdf` | the six figures |

To build, put the files of the official IEEE Access LaTeX template (`ieeeaccess.cls`, `IEEEtran.cls`, `IEEEtran.bst`,
`spotcolor.sty`, the logo and bullet images and the font files) next to `paper.tex`. They are not redistributed here.
Then run `pdflatex paper`, `bibtex paper`, and `pdflatex paper` twice.

`../paper2_draft.md` and `../src/` are the earlier single-column draft (v166) of the same paper.
The result files are described in `../../results/README.md`.
