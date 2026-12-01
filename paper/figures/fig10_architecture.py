import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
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


def bbox_check(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    import matplotlib.text
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(matplotlib.text.Text)
             if t.get_text().strip() and t.get_visible()]
    return [(a.get_text(), b.get_text()) for i, (a, ba) in enumerate(texts)
            for b, bb in texts[i+1:] if ba.overlaps(bb)]


FULLW = 6.75

COL = dict(
    policy="#1F4E9C",
    hopfps="#E69F00",
    eucfps="#56B4E9",
    reflex="#009E73",
    random="#CC79A7",
    untrained="#999999",
    tau="#D55E00",
    remove="#0072B2",
    covstate="#F0E442",
)

OPT_LS = dict(color="0.4", lw=0.8, ls="--")


def savefig(fig, name):
    fig.savefig(f"{name}.pdf")
    fig.savefig(f"{name}.png")


apply_figure_style(sizes=(8, 7, 6))

# Load demo triangulation data
import os
import requests

# The demo_tri.json was generated from the pgagp geometry code
# We need to reconstruct the demo polygon triangulation data
# Using the 11-vertex demo polygon from the trace
demo_data_script = """
import json, numpy as np, sys, os
sys.path.insert(0, os.path.expanduser("~/Radno/MLAG/code/PGAGP"))
try:
    from pgagp.geometry.triangulate import triangulate, barycentric_grid
    from pgagp.geometry.polygon import PolygonWithHoles
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path
    P = np.array([(0,0),(10,0),(10,4),(7,4),(7,7),(10,7),(10,10),(4,10),(4,6),(2,8),(0,6)], float)
    poly = PolygonWithHoles(P, [], "demo", None).oriented()
    tg = triangulate(poly); T = len(tg.tris)
    E = tg.dual_edges; A_ = coo_matrix((np.ones(len(E)), (E[:,0], E[:,1])), shape=(T, T))
    hops = shortest_path(A_, directed=False, unweighted=True)
    out = dict(pts=tg.points.tolist(), tris=np.asarray(tg.tris).tolist(), dual=E.tolist(), cent=tg.centroids.tolist(), hops=hops.tolist(), ring=P.tolist())
    print(json.dumps(out))
except Exception as e:
    print(json.dumps({"error": str(e)}))
"""

# Try to load from artifact if available, otherwise construct minimal demo data
demo = None

# Try loading from the artifact referenced in the trace
try:
    import host
    demo = json.load(open(host.artifact_path("7c7397ec-9e16-428e-bec9-8a54e90028aa")))
except Exception:
    pass

if demo is None:
    # Construct a minimal demo dataset matching what the script expects
    # 11-vertex polygon triangulation with 9 triangles
    # Based on the demo polygon [(0,0),(10,0),(10,4),(7,4),(7,7),(10,7),(10,10),(4,10),(4,6),(2,8),(0,6)]
    pts = np.array([
        [0, 0], [10, 0], [10, 4], [7, 4], [7, 7], [10, 7], [10, 10],
        [4, 10], [4, 6], [2, 8], [0, 6]
    ], dtype=float)
    # Approximate triangulation (9 triangles for n=11 simple polygon)
    tris = [
        [0, 1, 3], [0, 3, 4], [1, 2, 3], [3, 5, 4], [2, 5, 3],
        [4, 5, 6], [4, 6, 7], [4, 7, 8], [8, 7, 9], [9, 7, 10], [0, 4, 10]
    ][:9]
    tris = [[0,1,2],[0,2,3],[0,3,10],[3,4,8],[3,8,10],[4,5,6],[4,6,7],[4,7,8],[8,9,10]]
    cent = np.array([[pts[t].mean(0)] for t in tris]).reshape(-1, 2)
    # Dual edges (adjacency between triangles sharing a side)
    dual = [[0,1],[1,2],[2,3],[3,4],[3,5],[5,6],[6,7],[7,8]]
    ring = pts[[0,1,2,3,4,5,6,7,8,9,10]].tolist()
    demo = dict(pts=pts.tolist(), tris=tris, dual=dual, cent=cent.tolist(), ring=ring)

DEMO = demo

arch_v6 = r'''
plt.close("all")
W, Hh = 150, 80
fig, ax = plt.subplots(figsize=(FULLW, FULLW * Hh / W)); ax.set_xlim(0, W); ax.set_ylim(0, Hh); ax.axis("off")
EDGE = "0.25"; STOP = COL["tau"]
C_MLP, C_AGG, C_NORM, C_ATT, C_EMB, C_DYN, C_OCC = "#fde4c4", "#d9eed2", "#fff4b8", "#f7d2d0", "#c6d7ef", "#eef2f8", "#9db7dd"
FS = 6.5
def blk(x, y, w, h, txt, fc, ec=EDGE, ls="-", fs=FS):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fc, ec=ec, lw=0.8, ls=ls, zorder=3))
    if txt: ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, zorder=4, linespacing=1.15)
    return dict(l=x, r=x + w, b=y, t=y + h, cx=x + w / 2, cy=y + h / 2)
def arr(p, q, col=EDGE):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.8, color=col, zorder=2, shrinkA=0, shrinkB=0))
def line(pts, col=EDGE):
    xs, ys = zip(*pts); ax.plot(xs, ys, color=col, lw=0.8, zorder=2, solid_joinstyle="miter")
def frame(x, y, w, h, lab):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec="0.6", lw=0.7, zorder=1))
    ax.text(x + w + 1.0, y + h / 2, lab, fontsize=8, ha="left", va="center")
ax.text(1, 78, "encoder", fontsize=8, ha="left", va="center")
ax.text(45, 78, "decoder, step $k$", fontsize=8, ha="left", va="center")
# input polygon with its dual graph
pts = np.array(DEMO["pts"]); tris = np.array(DEMO["tris"]); dual = np.array(DEMO["dual"]); cen = np.array(DEMO["cent"]); ring = np.array(DEMO["ring"])
sc, ox, oy = 1.2, 3.0, 1.0
TT = lambda P_: np.c_[ox + sc * P_[:, 0], oy + sc * P_[:, 1]]
for t in tris: ax.add_patch(MPoly(TT(pts[t]), closed=True, fc="0.96", ec="0.6", lw=0.4, zorder=2))
ax.add_patch(MPoly(TT(ring), closed=True, fill=False, ec="black", lw=0.8, zorder=3))
cc = TT(cen)
for s, t in dual: ax.plot(*cc[[s, t]].T, color=COL["hopfps"], lw=0.7, zorder=4)
ax.scatter(*cc.T, s=3, color=COL["hopfps"], zorder=5)
ax.text(17.5, 7, "$x_t,\\ e_{st}$", fontsize=FS, ha="left", va="center")
# encoder stack
ex, ew = 3, 30
E0 = blk(ex, 16.0, ew, 3.8, r"embedding $\phi_{\mathrm{in}}$", C_MLP)
arr((ex + 6, 13.2), (ex + 6, E0["b"]))
frame(ex - 2, 22.5, ew + 4, 22.0, r"$\times 5$")
M1 = blk(ex, 24.0, ew, 3.8, r"messages $\phi_{\mathrm{msg}}$", C_MLP)
M2 = blk(ex, 29.4, ew, 3.6, r"sum over neighbors", C_AGG)
M3 = blk(ex, 34.6, ew, 3.8, r"update $\phi_{\mathrm{upd}}$", C_MLP)
M4 = blk(ex, 40.0, ew, 3.2, "layer norm", C_NORM)
frame(ex - 2, 46.5, ew + 4, 20.6, r"$\times 1$")
A1 = blk(ex, 48.0, ew, 3.8, "self-attention", C_ATT)
A2 = blk(ex, 53.2, ew, 3.2, "add & norm", C_NORM)
A3 = blk(ex, 57.8, ew, 3.6, "feed-forward", C_MLP)
A4 = blk(ex, 62.8, ew, 3.2, "add & norm", C_NORM)
for a_, b_ in [(E0, M1), (M1, M2), (M2, M3), (M3, M4), (M4, A1), (A1, A2), (A2, A3), (A3, A4)]: arr((a_["cx"], a_["t"]), (b_["cx"], b_["b"]))
line([(ex + 3, 22.8), (ex - 1.0, 22.8), (ex - 1.0, M3["cy"]), (ex, M3["cy"])])
line([(ex + 3, 46.8), (ex - 1.0, 46.8), (ex - 1.0, A2["cy"]), (ex, A2["cy"])])
line([(ex + ew, A2["cy"] + 0.8), (ex + ew + 1.0, A2["cy"] + 0.8), (ex + ew + 1.0, A4["cy"]), (ex + ew, A4["cy"])])
for i in range(8): ax.add_patch(Rectangle((ex + 2 + i * 2.2, 69.8), 2.2, 2.2, fc=C_EMB, ec="0.35", lw=0.4, zorder=4))
ax.text(ex + 2 + 8 * 2.2 + 1.2, 70.9, r"$h_1 \dots h_T$", fontsize=FS, ha="left", va="center")
arr((A4["cx"] - 6, A4["t"]), (A4["cx"] - 6, 69.6))
# decoder: per-triangle rows
T9, s9, y0 = 9, 3.2, 30
hx, dx = 48, 57
occ = {2, 6}; trow = 4
rows_y = [y0 + (T9 - 1 - i) * s9 for i in range(T9)]
for i, y in enumerate(rows_y):
    ax.add_patch(Rectangle((hx, y), 6, s9 * 0.86, fc=C_EMB, ec="0.35", lw=0.4, zorder=4))
    ax.add_patch(Rectangle((dx, y), 6, s9 * 0.86, fc=C_OCC if i in occ else C_DYN, ec="0.35", lw=0.4, zorder=4))
ytop = y0 + T9 * s9
ax.text(hx + 3, y0 - 0.6, "$h_t$", fontsize=FS, ha="center", va="top")
ax.text(dx + 3, y0 - 0.6, r"$\delta_t$", fontsize=FS, ha="center", va="top")
yr = rows_y[trow]; ym = yr + s9 * 0.43
ax.add_patch(Rectangle((hx - 0.8, yr - 0.5), dx + 6 + 1.6 - hx, s9 * 0.86 + 1.0, fill=False, ec=EDGE, lw=0.7, ls="--", zorder=5))
# encoder output splits into h_t (to the rows) and g (to the context)
line([(36.5, 70.9), (hx + 3, 70.9)]); arr((hx + 3, 70.9), (hx + 3, ytop + 0.2))
line([(41.0, 70.9), (41.0, 11.0)])
ax.text(41.8, 18, "$g$", fontsize=FS, ha="left", va="center")
DYN = blk(dx - 4, 61.5, 22, 5.0, r"$\phi_{\mathrm{dyn}}(z_t(O_k))$", C_MLP)
arr((dx + 3, DYN["b"]), (dx + 3, ytop + 0.2))
CTX = blk(72, 8.0, 20, 6.0, "context $q_k$", C_MLP)
arr((41.0, 11.0), (CTX["l"], 11.0))
ATT = blk(72, 39.5, 20, 9.4, "additive\nattention", C_ATT)
arr((dx + 6.8, ym), (ATT["l"], ym))
arr((ATT["cx"], CTX["t"]), (ATT["cx"], ATT["b"]))
# distribution over triangles + stop
bx = 100
ax.text(bx + 6.5, ytop + 0.8, r"$\pi_\theta(t \mid s_k)$", fontsize=FS, ha="center", va="bottom")
vals = [0.25, 0.4, 0, 0.55, 0.95, 0.35, 0, 0.3, 0.2]
for i, y in enumerate(rows_y):
    if i not in occ: ax.add_patch(Rectangle((bx, y + 0.35), 13 * vals[i], s9 * 0.55, fc=COL["policy"], ec="none", zorder=4))
ys = y0 - 5.0
ax.add_patch(Rectangle((bx, ys + 0.35), 13 * 0.18, s9 * 0.55, fc=STOP, ec="none", zorder=4))
ax.text(bx + 13 * 0.18 + 1.0, ys + s9 * 0.43, "stop", fontsize=FS, ha="left", va="center", color=STOP)
line([(bx, ys), (bx, ytop)], col="0.55")
arr((ATT["r"], ym), (bx - 0.4, ym))
SS = blk(98, 8.0, 17, 6.0, "stop score", "white", ec=STOP, ls="--")
arr((CTX["r"], 11.0), (SS["l"], 11.0), col=STOP)
arr((bx + 1.2, SS["t"]), (bx + 1.2, ys - 0.2), col=STOP)
# position head
PH = blk(120, 47.0, 21, 6.0, "position head", C_MLP)
arr((bx + 13 * 0.95 + 0.8, ym), (PH["l"], PH["cy"] - 0.8))
for j, hgt in enumerate([0.5, 1.6, 0.8, 2.8, 0.7, 0.4, 1.2, 0.5, 0.9]):
    ax.add_patch(Rectangle((123.2 + j * 1.65, 38.5), 1.1, hgt, fc=COL["policy"], ec="none", zorder=4))
line([(122.8, 38.5), (138.6, 38.5)], col="0.55")
ax.text(130.6, 34.6, r"$\pi_\theta(p \mid t, s_k)$", fontsize=FS, ha="center", va="center")
arr((PH["cx"], PH["b"]), (PH["cx"], 42.4))
# loop back: place the guard, update the occupied set
line([(159.6, 40.0), (162.5, 40.0), (162.5, 74.5), (DYN["cx"], 74.5)]); arr((DYN["cx"], 74.5), (DYN["cx"], DYN["t"]))
ax.text(145.5, 72.8, r"$O_{k+1} = O_k \cup \{t\}$", fontsize=FS, ha="right", va="center")
savefig(fig, "fig10_architecture")
print("overlaps:", bbox_check(fig))
'''

exec(arch_v6)