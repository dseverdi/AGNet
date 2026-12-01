"""Figure 3 of the paper, "One test polygon" (n = 88, optimum 12 guards).
Output: fig0_method_example.pdf / .png.  Input: ex_rand88.json.
Run in a kernel where the figure-style skill is loaded (fig_common.py calls apply_figure_style):
    exec(open('fig0.py').read())
Designed for inclusion at width 6.5 in with a height limit of 4.35 in; all text is 8 pt or 9 pt at that size.
Only presentation is set here; every plotted value comes unchanged from ex_rand88.json."""
import os, json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
from matplotlib.patches import Polygon as MPoly
from matplotlib.collections import LineCollection

exec(open('fig_common.py').read())          # COL, savefig, bbox_check; sets the shared style

FS, FS_TITLE = 8, 9                          # the only two font sizes in the figure
mpl.rcParams.update({'font.size': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
                     'legend.fontsize': FS, 'axes.titlesize': FS_TITLE})

_ART = ("C:/Users/dseve/.claude-science/orgs/477c2899-f1e7-4358-8078-6d3c130450c6/artifacts/proj_a887c8d54a99/"
        "5b91fbfd-0acd-497b-aede-c94d1aacf0c2/vffbd16ba_ex_rand88.json")
_SRC = next(p for p in ('ex_rand88.json', 'data/ex_rand88.json', _ART) if os.path.exists(p))
E = json.load(open(_SRC))
pts = np.array(E['tri_points']); tris = np.array(E['tris']); outer = np.array(E['outer'])
cen = np.array(E['centroids']); cand = np.array(E['cand_xy']); G = E['G']
seq = np.array(E['seq_xy']); pref = np.array(E['prefix_cov']); opt = np.array(E['opt_xy'])
hops = np.array(E['hops_from_first'])

POL = COL['policy']; OPTC = '#c0392b'; GREY = '#888888'; ORANGE = '#e69f00'
assert POL == '#1f4e9c'

# ---- layout in inches (figure 6.46 x 4.30; saved page stays within 6.5 x 4.35) ----
FW, FH = 6.46, 4.35
SQ = 1.95                                    # side of each square polygon panel
X0 = [0.08, 2.19, 4.30]                      # left edges of panels a, b, c
Y_TOP = FH - 0.27 - SQ                       # bottom of the polygon panels
D_L, D_B, D_W, D_H = 0.50, 0.36, 5.88, 1.14  # panel d


def inch_axes(fig, l, b, w, h):
    return fig.add_axes([l / FW, b / FH, w / FW, h / FH])


fig = plt.figure(figsize=(FW, FH))
axA = inch_axes(fig, X0[0], Y_TOP, SQ, SQ); axB = inch_axes(fig, X0[1], Y_TOP, SQ, SQ)
axC = inch_axes(fig, X0[2], Y_TOP, SQ, SQ); axD = inch_axes(fig, D_L, D_B, D_W, D_H)


def draw_poly(ax, lw=1.0):
    ax.add_patch(MPoly(outer, closed=True, fill=False, lw=lw, ec='black', zorder=3))
    ax.set_xlim(outer[:, 0].min() - 1.2, outer[:, 0].max() + 1.2)
    ax.set_ylim(outer[:, 1].min() - 1.2, outer[:, 1].max() + 1.2)
    ax.set_aspect('equal'); ax.set_axis_off()


# ---- a) triangulation and dual graph ----
segs = [[pts[t[i]], pts[t[(i + 1) % 3]]] for t in tris for i in range(3)]
de = np.array(E['dual_edges'])
draw_poly(axA)
axA.add_collection(LineCollection(segs, colors='#bbbbbb', lw=0.4, zorder=1))
axA.add_collection(LineCollection([[cen[a], cen[b]] for a, b in de], colors=ORANGE, lw=0.7, zorder=2))
axA.scatter(cen[:, 0], cen[:, 1], s=3, c=ORANGE, zorder=2)

# ---- b) hops from the first guard ----
cmap = plt.get_cmap('Blues_r'); hmax = hops.max(); t0 = E['seq_tris'][0]; c0 = cand[t0 * G:(t0 + 1) * G]
for ti, t in enumerate(tris):
    axB.add_patch(MPoly(pts[t], closed=True, fc=cmap(hops[ti] / max(1, hmax) * 0.85), ec='white', lw=0.3, zorder=1))
draw_poly(axB)
axB.scatter(c0[:, 0], c0[:, 1], s=9, c=OPTC, zorder=4)
axB.scatter(pts[tris[t0]][:, 0], pts[tris[t0]][:, 1], s=9, marker='s', c=OPTC, zorder=4)
axB.scatter(*seq[0], s=120, marker='*', facecolor='white', edgecolor='black', linewidth=0.9, zorder=6)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(0, hmax))
cax = inch_axes(fig, X0[1] + 0.375, Y_TOP - 0.13, 1.20, 0.07)
cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
cb.set_ticks([0, 10, 20, 30])
cb.set_label('hops from the first guard', fontsize=FS, labelpad=2)
cb.ax.tick_params(labelsize=FS, length=2.5, pad=1.5)

# ---- c) policy order and optimum ----
draw_poly(axC)
unc = E['uncovered99']
geoms = ([unc] if unc['type'] == 'Polygon' else [dict(type='Polygon', coordinates=cc) for cc in unc['coordinates']]) if unc else []
for gm in geoms:
    axC.add_patch(MPoly(np.array(gm['coordinates'][0]), closed=True, fc='#f4a582', ec='#f4a582', lw=0.8, zorder=2))
k99 = E['cut99_k']; kown = E['own_k']; k100 = E['cut100_k']
axC.scatter(opt[:, 0], opt[:, 1], s=34, marker='x', c=OPTC, lw=1.3, zorder=4, label=f'optimum ({len(opt)})')
axC.scatter(seq[:k99, 0], seq[:k99, 1], s=20, c=POL, zorder=5, label=f'policy, first {k99}')
# Offset (points) of the centre of each order number from its dot. Presentation only: chosen so that no number
# covers a dot, a cross, the polygon outline or another number. Numbers further than LEADER_MIN from their dot
# get a thin leader line that ends at the dot centre.
OFF = {1: (5.5, 5.5), 2: (-6.5, 6.5), 3: (-7.5, -2.0), 4: (-2.0, 7.0), 5: (-7.5, -2.0), 6: (-7.0, -2.0), 7: (0.0, -8.0), 8: (7.5, -2.0), 9: (-10.5, 10.5), 10: (9.5, -5.5), 11: (0.0, -8.0), 12: (8.5, 5.0), 13: (-8.5, 6.0), 14: (10.5, -3.0)}
LEADER_MIN = 3.0   # leader when the gap between number and dot edge exceeds this (points)
DOT_R = np.sqrt(20) / 2
halo = [mpe.withStroke(linewidth=1.8, foreground='white')]
for i, (x, y) in enumerate(seq[:k99]):
    dx, dy = OFF.get(i + 1, (6.0, 5.0))
    hw, hh = 2.55 * len(str(i + 1)), 2.9                       # half-extent of the number in points
    gap = np.hypot(max(abs(dx) - hw, 0), max(abs(dy) - hh, 0)) - DOT_R
    far = gap > LEADER_MIN
    axC.annotate(str(i + 1), (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=FS, color=POL,
                 ha='center', va='center', zorder=7, path_effects=halo,
                 arrowprops=dict(arrowstyle='-', color=POL, lw=0.6, shrinkA=0.5, shrinkB=0, zorder=3.5) if far else None)
axC.legend(loc='upper left', frameon=False, bbox_to_anchor=(0.20, -0.03), ncol=1, handletextpad=0.3,
           labelspacing=0.35, borderaxespad=0.0, borderpad=0.0)

# ---- d) coverage under the three stops ----
k = np.arange(1, len(pref) + 1)
axD.plot(k, pref * 100, '-o', ms=3.5, color=POL)
axD.axhline(99, color=GREY, lw=0.8, ls='--')
axD.axhline(100, color=GREY, lw=0.8, ls=':')
axD.axvline(kown, color=ORANGE, lw=1.5)
axD.axvline(k99, color=POL, lw=1.3)
axD.axvline(k100, color='black', lw=1.1)
axD.text(kown - 0.3, 85.6, f'own stop\n$k$ = {kown}', color=ORANGE, fontsize=FS, va='bottom', ha='right', linespacing=1.15)
axD.text(k99 + 0.3, 85.6, f'99% cut\n$k$ = {k99}', color=POL, fontsize=FS, va='bottom', ha='left', linespacing=1.15)
axD.text(k100 - 0.3, 85.6, f'100% cut\n$k$ = {k100}', color='black', fontsize=FS, va='bottom', ha='right', linespacing=1.15)
axD.text(30.3, 98.75, '99%', color=GREY, fontsize=FS, va='top', ha='right')
axD.set_xlabel('guards placed, $k$', labelpad=2); axD.set_ylabel('exact coverage (%)', labelpad=3)
axD.set_ylim(85, 100.8); axD.set_xlim(0.5, 30.5); axD.set_xticks([1, 5, 10, 15, 20, 25, 30])
axD.set_yticks([85, 90, 95, 100])
axD.tick_params(labelsize=FS, length=3, pad=2)
axD.spines[['top', 'right']].set_visible(False)

titles = {axA: 'a)  Triangulation, dual graph', axB: 'b)  Hops from the first guard',
          axC: 'c)  Policy order, optimum', axD: 'd)  Coverage under the three stops'}
for ax, s in titles.items():
    x_in = (0.0 if ax is not axD else X0[0] - D_L)           # the four titles share one left edge logic
    w_in = ax.get_position().width * FW; h_in = ax.get_position().height * FH
    ax.text(x_in / w_in, 1.0 + (0.045 if ax is axD else 0.095) / h_in, s, transform=ax.transAxes, fontsize=FS_TITLE, va='bottom', ha='left')

savefig(fig, 'fig0_method_example')
