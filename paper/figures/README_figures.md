# Figures of the paper: files, scripts and inputs

All figures are vector PDF, drawn by a script with the shared style file `fig_common.py`
(it calls `apply_figure_style()`; text width 6.5 in).

Text size at the printed size, measured in the built PDF of v165 from the height of the digits (2026-11-24): Figure 3 at least 8.3 pt, Figure 4 8.1 pt, Figure 5 8.5 pt, Figure 6 8.3 pt. Figures 1 and 2 do not meet 8 pt: their main text is 8 pt, but subscripts and small digits are 5.7 pt.
Package versions of the last regeneration (2026-11-24): matplotlib 3.11.2, numpy 2.4.6, pandas 2.3.3.

| figure in the paper | file | script | inputs |
|---|---|---|---|
| 1, representation | fig9_representation.pdf (same as fig_representation.pdf) | fig1_representation.py | demo_tri.json |
| 2, network | fig10_architecture.pdf | fig10_architecture.py | none (schematic) |
| 3, one test polygon | fig0_method_example.pdf | fig0.py | ex_rand88.json |
| 4, coverage targets | fig8_threshold_sensitivity.pdf | fig8.py | fig_threshold_data.csv |
| 5, price of the stop | fig2_price_of_stop.pdf | fig5_price_of_stop.py | fig2_data.csv (written by fig2.py) |
| 6, polygons with holes | fig4_exposure_ladder.pdf | fig6_holes.py | fig6_holes_data.csv (per-set means of the stage5 result files of the hole families and the map, with source file and column per row) |

Figure 3, panel (d), has one series and no legend: the series is named by the axis label (exact coverage) and by the caption. An earlier version had a legend, which the k = 27 line crossed.
Figure 4 has seven orderings since v164 (hop-FPS at a corner added, data in fig_threshold_data.csv).

The numbers in the file names are historical and do not follow the figure numbers of the paper.
