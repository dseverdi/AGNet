import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly

# skill:figure-style kernel.py (auto-injected on skill load)
META_GREY = "#888888"


def apply_figure_style(*, frame="open", font=None, sizes=(8, 7, 6), grid=False):
    import matplotlib as mpl
    if frame not in ("open", "boxed", "none"):
        raise ValueError(f"frame must be 'open'|'boxed'|'none', got {frame!r}")

    try:
        import os, sys, glob, matplotlib.font_manager as fm
        fdir = os.path.join(os.environ.get("CONDA_PREFIX") or sys.prefix, "fonts")
        if os.path.isdir(fdir):
            known = {f.fname for f in fm.fontManager.ttflist}
            for f in glob.glob(os.path.join(fdir, "*.ttf")):
                if f not in known:
                    fm.fontManager.addfont(f)
    except Exception:
        pass
    base, secondary, tick = sizes
    boxed = (frame == "boxed")
    rc = {
        "font.family": "sans-serif",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "legend.fontsize": secondary,
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed,
        "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
        "axes.grid": bool(grid),
        "legend.frameon": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.labelweight": "normal",
        "lines.linewidth": 1.2,
        "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    if font:
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    mpl.rcParams.update(rc)


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    import matplotlib.pyplot as plt
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    s = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, s, transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


apply_figure_style(sizes=(8, 7, 6))
# shared paper style (COL, savefig, bbox_check); needs apply_figure_style defined above
exec(open("fig_common.py").read())

# Print size: the paper includes this figure at width 6.5 in (height limit 3.78 in).
# The figure is designed at 6.5 in wide; the panels use 6.42 in of it, so the cropped page is slightly
# narrower than 6.5 in, the print scale is just above 1 and every text, set at FS = 8 pt, prints at >= 8 pt.
FS = 8
FIG_W = 6.5
PANEL_W = [1.62, 1.66, 1.45, 1.45]   # inches; a) is as wide as its title, b) holds the coordinate labels
PANEL_H = 1.45                        # inches; the polygon in a), c), d) is drawn at the same size
GAP, MARGIN = 0.08, 0.02              # inches
TITLE_DY = 0.11                       # inches from panel top to title baseline
FIG_H = MARGIN + PANEL_H + TITLE_DY + 0.15


d = json.load(open("handoff/demo_tri.json"))
pts = np.array(d["pts"])
tris = np.array(d["tris"])
dual = np.array(d["dual"])
cen = np.array(d["cent"])
hops = np.array(d["hops"])
ring = np.array(d["ring"])
bary = np.array(d["bary"])

GREY = "0.55"
ORANGE = "#E69F00"
BLUE = "#1F4E9C"
RED = "#C0392B"


def outline(ax, fill=True):
    if fill:
        ax.add_patch(MPoly(ring, closed=True, fill=True, fc="0.96", ec="none", zorder=0))
    ax.add_patch(MPoly(ring, closed=True, fill=False, ec="black", lw=1.1, zorder=7))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 10.5)


def tri_edges(ax, lw=0.6, col=GREY):
    for t in tris:
        ax.add_patch(MPoly(pts[t], closed=True, fill=False, ec=col, lw=lw, zorder=2))


C = np.concatenate([bary @ pts[t] for t in tris])
occ = [int(np.argmin(np.hypot(*(cen - np.array([8.6, 8.6])).T))),
       int(np.argmin(np.hypot(*(cen - np.array([2.0, 2.0])).T)))]
hmin = hops[:, occ].min(1)

plt.close("all")
fig = plt.figure(figsize=(FIG_W, FIG_H))
axes, x0 = [], MARGIN
for pw in PANEL_W:
    axes.append(fig.add_axes([x0 / FIG_W, MARGIN / FIG_H, pw / FIG_W, PANEL_H / FIG_H]))
    x0 += pw + GAP
assert x0 - GAP + MARGIN <= FIG_W + 1e-9

ax = axes[0]
outline(ax)
ax.set_anchor("W")
tri_edges(ax)
for s, t in dual:
    ax.plot(*cen[[s, t]].T, color=ORANGE, lw=1.1, zorder=3)
ax.scatter(*cen.T, s=10, color=ORANGE, zorder=4)

ax = axes[1]
V = np.array([[0, 0], [1, 0], [0.32, 0.86]])
ax.add_patch(MPoly(V, closed=True, fc="0.96", ec="none", zorder=0))
for i in range(1, 5):
    for j in range(3):
        a, b, cc = V[j], V[(j + 1) % 3], V[(j + 2) % 3]
        p = a * (i / 5) + b * (1 - i / 5)
        q = a * (i / 5) + cc * (1 - i / 5)
        ax.plot(*np.array([p, q]).T, color="0.8", lw=0.5, zorder=1)
ax.add_patch(MPoly(V, closed=True, fill=False, ec="black", lw=1.1, zorder=2))
X = bary @ V
ax.scatter(*X.T, s=20, color=BLUE, zorder=3)
ax.scatter(*V.T, s=20, marker="s", color=RED, zorder=3)
i113 = int(np.argmin(np.abs(bary - np.array([.2, .2, .6])).sum(1)))
i122 = int(np.argmin(np.abs(bary - np.array([.2, .4, .4])).sum(1)))
# coordinate labels sit right of the triangle; the leader starts at the label and ends on its candidate
for idx, lab, lx, ly in [(i113, "(1,1,3)/5", 0.70, X[i113][1] + 0.12),
                         (i122, "(1,2,2)/5", 0.82, X[i122][1] + 0.02)]:
    ax.annotate(lab, X[idx], xytext=(lx, ly), fontsize=FS, color=BLUE, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5, shrinkA=2, shrinkB=0, relpos=(0, 0.5)))
for (x, y), lab, dx, dy, ha, va in zip(V, ["$v_1$", "$v_2$", "$v_3$"],
                                         [-0.05, 0.05, -0.06], [-0.03, -0.03, 0.0],
                                         ["right", "left", "right"], ["top", "top", "center"]):
    ax.text(x + dx, y + dy, lab, fontsize=FS, ha=ha, va=va)
ax.set_aspect("equal")
ax.axis("off")
ax.set_xlim(-0.17, 1.27)
ax.set_ylim(-0.17, 0.95)

ax = axes[2]
outline(ax)
tri_edges(ax, lw=0.5, col="0.72")
ax.scatter(*C.T, s=4, color=BLUE, zorder=3)
ax.scatter(*ring.T, s=11, marker="s", color=RED, zorder=8)

ax = axes[3]
outline(ax, fill=False)
for t, tri in enumerate(tris):
    ax.add_patch(MPoly(pts[tri], closed=True,
                       fc="#A9C1E3" if t in occ else "white",
                       ec=GREY, lw=0.6, zorder=2))
    if t not in occ:
        ax.text(*cen[t], f"{int(hmin[t])}", ha="center", va="center", fontsize=FS, zorder=5)
for t, pi in zip(occ, [1, 4]):
    g = bary[pi] @ pts[tris[t]]
    ax.scatter(*g, s=46, marker="*", color=BLUE, ec="black", lw=0.4, zorder=6)

TITLES = ["a) Triangulation, dual graph", "b) Candidates in a triangle",
          "c) Candidate set $C(P)$", "d) State after two guards"]
x0 = MARGIN
for pw, tt in zip(PANEL_W, TITLES):
    fig.text(x0 / FIG_W, (MARGIN + PANEL_H + TITLE_DY) / FIG_H, tt, ha="left", va="baseline", fontsize=FS)
    x0 += pw + GAP

savefig(fig, "fig_representation")

# ---- checks: overlapping text boxes, printed font size ----
import pypdfium2 as pdfium
overlaps = bbox_check(fig)
page = pdfium.PdfDocument("fig_representation.pdf")[0]
w_in, h_in = page.get_width() / 72, page.get_height() / 72
scale = min(6.5 / w_in, 3.78 / h_in)
sizes = sorted({t.get_fontsize() for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()})
print("bbox_check:", overlaps)
print(f"pdf page {w_in:.4f} x {h_in:.4f} in, print scale {scale:.4f}, font sizes {sizes}, "
      f"smallest printed {min(sizes) * scale:.3f} pt")
assert min(sizes) * scale >= 8.0 and len(sizes) <= 3
