# AGNet: what a geometry-only policy learns about point-guard placement

Code, benchmark and paper for

> *Where, but not how many: what a geometry-only policy learns about point-guard placement.*
> D. Ševerdija, J. Maltar, J. Benić, D. Matijević. School of Applied Mathematics and Informatics, University J. J. Strossmayer of Osijek. Manuscript, 2026.

## What the paper does

The point-guard Art Gallery Problem asks for the fewest points from which an entire polygon is visible. We train a reinforcement-learning policy whose state is the constrained Delaunay triangulation of the polygon and the set of triangles that already hold a guard. The policy never receives a visibility polygon or a coverage value, in training or at inference. Visibility reaches it only through the training reward. We measure its two decisions separately, namely where the next guard goes and when to stop, against exact optima.

- **Placement.** Cut at 99% coverage, the learned placement order needs 1.09 times the full-coverage optimum, against 1.56 times for the best hand-crafted ordering. The advantage holds at every coverage target below 100% that we tested and is lost at full coverage. Restricted to vertices, the same configuration needs 1.01 times the vertex-guard optimum.
- **Stop.** The policy's own stop lands short of the 99% target on a quarter to a third of the polygons. A supervised head on the frozen state needs 44–56% more guards than the exact 99% cut to reach the target on 99% of the polygons. One exact coverage query at inference removes this cost and gives 99% coverage with 1.05 times the optimum in about 0.3 s per polygon.
- **Benchmark.** Exact point-guard optima with coordinates for 13,105 polygons (12,468 AGPIL polygons and 637 AGP2013 polygons with holes), paired with certified vertex-guard optima for the same polygons.

## Layout

| folder | content |
|---|---|
| `code/` | the `pgagp` Python package (geometry, triangulation and candidate positions, exact visibility, policy, PO/BT training, evaluation), its tests, and in `code/scripts/` the drivers used for every experiment in the paper. See `code/README.md`. |
| `dataset/agp_pgvg_v1.1/` | the released benchmark AGP-PGVG v1.1 with exact point-guard optima with coordinates paired with certified vertex-guard optima, manifests per split, `SHA256SUMS`, and a README on how the optima were computed and verified. `dataset/agp_pgvg_v1.1.tgz` is the same release as one archive. Polygon files are not redistributed. Use the AGPIL and AGP2013 originals. |
| `results/` | per-polygon evaluation outputs behind the tables and figures of the paper. See `results/README.md`. |
| `paper/` | `paper2_draft.md` (Markdown master), `paper2_tmlr.pdf` (build with authors), `paper2_tmlr_anon.pdf` (anonymous build for double-blind review), `src/` (LaTeX sources, bibliography, TMLR style files, figure PDFs and the build scripts) and `figures/` (one script per figure with its input data, see `paper/figures/README_figures.md`). |
| `paper/ieee-access/` | the manuscript as submitted to IEEE Access on 2 December 2026: LaTeX source, bibliography and figures (tag `ieee-access-submitted`) |
| `docs/` | the annotated related-work survey with its bib file. |

## Reproducing the paper

1. Install the `pgagp` package from `code/` (CGAL-based visibility through scikit-geometry, PyTorch). Run `python code/tests/run_all.py`.
2. Point `DATASET_PATH` at the AGPIL polygons and `PGAGP_CACHE` at a cache directory. The drivers in `code/scripts/` train the policies (`pgagp/train/po_bt.py`, launched by the `run_*.sh` scripts), evaluate the own stop and the coverage cuts (`eval_policy.py`, `geo_baselines.py`, `geo_baselines_thr.py`), run single-query inference with removal (`stage5_split.py`), train and sweep the stop head (`stophead_train.py`, `stophead_sweep.py`) and compute the exact references (`label_agsol.py`, `exact_optvg.py`, `vg_audit.py`, `build_release.py`).
3. Figures are drawn by `python <script>` inside `paper/figures/`, with `figdata.tgz` extracted to `data/` for the scripts that read result files.
4. The paper is built inside `paper/src/`. `build_lib.build_all` turns `paper2_draft.md` into `body.md`. Then run `pandoc body.md -f markdown -t latex --natbib -o body.tex`, `python fix_tables.py`, and `pdflatex main.tex`, `bibtex main`, `pdflatex main.tex` twice. `anon.sh` builds the anonymous version from `main_anon.tex`. Both builds have 23 pages.

## Exact solvers used

Point-guard optima come from AGSol (Tozoni, de Rezende and de Souza, ACM TOMS Algorithm 966) with GLPK, and with Gurobi for the hard instances. Vertex-guard optima come from an iterative witness integer linear program solved with HiGHS and are certified by an independent exact visibility oracle (CGAL). See `dataset/agp_pgvg_v1.1/README.md`.

## History

This repository holds only the final approach of the project. Its history starts with one commit of December 2026. Earlier experiments, the earlier vertex-guard code that used to live in this repository, and the longer 37-page version of the paper were removed from the history.

## Licence and citation

- The code in `code/` is under the MIT License (`LICENSE`).
- The benchmark in `dataset/` and the result files in `results/` are under CC BY 4.0 (`LICENSE-DATA.md`).
- The manuscript files in `paper/` are not covered by these licences. They are left out of the archived releases (`.gitattributes`).

To cite the benchmark or the code, use `CITATION.cff`.
