exec(open("fig_common.py", encoding="utf-8").read())
# Figure 6: transfer to polygons with holes and to the map. All plotted values are read from fig6_holes_data.csv
# (per-set means of the per-polygon stage5 result files). One row per stopping rule: the exact 99% cut followed by
# removal, the policy's own stop, the exact 100% cut followed by removal. The fine-tuned policy is the mean of three
# seeds (bar) with the seeds as dots. Text is 8 pt at a 6.5 in print width.
import matplotlib
from matplotlib.patches import Rectangle
from decimal import Decimal, ROUND_HALF_UP
def rhu(v, nd):
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))

COL["ft"] = "#117a9b"   # fine-tuned policy: its own hue, used for no other method in the paper
F = pd.read_csv("fig6_holes_data.csv")
FAM = ["gB", "gD-ortho", "gD-simple"]; MAP = "Tvrđa"; SEEDS = [1234, 11, 22]; OPT_MAP = 49
M = [("random order", COL["random"]), ("zero-shot policy", COL["zero"]), ("fine-tuned policy", COL["ft"]), ("greedy with visibility", COL["wgreedy"])]
def val(st, method, q, seed=1234):
    d = F[(F.set == st) & (F.method == method) & (F.quantity == q) & (F.seed == seed)]
    return float(d.value.item()) if len(d) == 1 else None
def ftv(st, q): return [val(st, "fine-tuned policy", q, s) for s in SEEDS]

FS = 8.0; W = 6.5
RH = 1.05                                             # height of every panel (in)
Y3 = 0.22; Y2 = Y3 + RH + 0.66; Y1 = Y2 + RH + 0.46; YT = Y1 + RH; H = YT + 0.60
fig = plt.figure(figsize=(W, H))
XF, WF, XM, WM = 0.52, 3.80, 5.02, 1.33               # left edge and width of the family and map panels (in)
def axes_in(x, y, w, h):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=FS, length=2.5); return ax
BW = 0.90; GAP = 0.6; JIT = [-0.24, 0.0, 0.24]
def xs(ng): return [[g * (4 + GAP) + j for j in range(4)] for g in range(ng)]
def setup_x(ax, ng, names, pad=2):
    X = xs(ng); ax.set_xlim(-0.62, X[-1][-1] + 0.62)
    ax.set_xticks([np.mean(x) for x in X]); ax.set_xticklabels(names, fontsize=FS); ax.tick_params(axis="x", length=0, pad=pad)
    return X
def ypp(ax): return (ax.get_ylim()[1] - ax.get_ylim()[0]) / (ax.get_position().height * H * 72)   # data units per point
def label(ax, x, y, txt, dy=1.5):
    ax.annotate(txt, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", va="bottom", fontsize=FS, zorder=8)
def dots(ax, x, ys):   # the three seeds of the fine-tuned policy
    ax.plot([x + j for j in JIT], ys, "o", ms=3.0, mfc="white", mec="black", mew=0.6, zorder=7, clip_on=False)

def panel(ax, sets, X, q, opt, nd, methods):
    """q = quantity in the data file; opt = level of the dashed optimum line; methods = indices of M that are drawn."""
    ax.axhline(opt, color="black", lw=0.8, ls="--", zorder=1)
    u = ypp(ax)
    for st, x in zip(sets, X):
        for j in methods:
            m, c = M[j]
            if m == "fine-tuned policy":
                sq = ftv(st, q); top = float(np.mean(sq)); txt = rhu(top, 1 if nd == 0 else nd)
            else:
                sq = None; top = val(st, m, q); txt = rhu(top, nd)
            ax.bar(x[j], top, BW, color=c, zorder=4)
            if sq is not None: dots(ax, x[j], sq)
            y0 = max(max(sq), top) if sq is not None else top
            dy = 3.0 if sq is not None else 1.5
            if y0 < opt and y0 + (dy + FS + 1.5) * u > opt: y0, dy = opt, 1.5      # keep the label clear of the dashed line
            label(ax, x[j], y0, txt, dy=dy)
def under(ax, x, txt):   # a number printed under a bar, below the axis
    ax.annotate(txt, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -6.5), textcoords="offset points", ha="center", va="top", fontsize=FS, annotation_clip=False)

YL = (0, 2.6); YTK = [0, 1, 2]; ML = (0, 105); MTK = [0, 50, 100]; ALL = [0, 1, 2, 3]; POL = [1, 2]
RL = r"guard ratio $k/\mathrm{OPT}_{\mathrm{PG}}$"
def fam_axes(y, pad=2):
    ax = axes_in(XF, y, WF, RH); X = setup_x(ax, 3, FAM, pad); ax.set_ylim(*YL); ax.set_yticks(YTK); ax.set_ylabel(RL, fontsize=FS); return ax, X
def map_axes(y, pad=2):
    ax = axes_in(XM, y, WM, RH); X = setup_x(ax, 1, [MAP], pad); ax.set_ylim(*ML); ax.set_yticks(MTK); ax.set_ylabel("guards", fontsize=FS); return ax, X
# row 1: exact 99% cut followed by removal
a, Xa = fam_axes(Y1); panel(a, FAM, Xa, "cut99_removal", 1.0, 2, ALL)
b, Xb = map_axes(Y1); panel(b, [MAP], Xb, "cut99_removal", OPT_MAP, 0, ALL)
# row 2: the policy's own stop, with the coverage reached printed under the bars
c, Xc = fam_axes(Y2, pad=16.5); panel(c, FAM, Xc, "own_stop", 1.0, 2, POL)
for st, x in zip(FAM, Xc):
    under(c, x[1], rhu(val(st, "zero-shot policy", "own_stop_pass_rate"), 0)); under(c, x[2], rhu(float(np.mean(ftv(st, "own_stop_pass_rate"))), 0))
d, Xd = map_axes(Y2, pad=16.5); panel(d, [MAP], Xd, "own_stop", OPT_MAP, 0, POL)
under(d, Xd[0][1], rhu(val(MAP, "zero-shot policy", "own_stop_coverage"), 1)); under(d, Xd[0][2], rhu(float(np.mean(ftv(MAP, "own_stop_coverage"))), 1))
# row 3: exact 100% cut followed by removal
e, Xe = fam_axes(Y3); panel(e, FAM, Xe, "cut100_removal", 1.0, 2, ALL)
g, Xg = map_axes(Y3); panel(g, [MAP], Xg, "cut100_removal", OPT_MAP, 0, ALL)
# panel titles (left-aligned at the left edge of the y labels)
def title(ax, x_in, txt): fig.text(x_in / W, ax.get_position().y1 + 0.06 / H, txt, fontsize=FS, ha="left", va="bottom")
title(a, 0.02, "a) Exact 99% cut + removal"); title(b, XM - 0.50, "b) Tvrđa map")
title(c, 0.02, "c) Own stop: guard ratio (bars) and pass rate (numbers below)"); title(d, XM - 0.50, "d) Tvrđa map, coverage below")
def rowlab(ax, x_in, txt):   # names the row of numbers printed under the bars
    fig.text(x_in / W, ax.get_position().y0 - (6.5 / 72) / H, txt, fontsize=FS, ha="left", va="top")
rowlab(c, 0.02, "pass rate (%)"); rowlab(d, XM - 0.50, "coverage (%)")
title(e, 0.02, "e) Exact 100% cut + removal"); title(g, XM - 0.50, "f) Tvrđa map")
# legend: two rows that read in bar order, drawn in figure inches
def sw(x, y, color, dot=False):
    ax_ = fig.add_axes([x / W, y / H, 0.26 / W, 0.11 / H]); ax_.axis("off"); ax_.set_xlim(0, 1); ax_.set_ylim(0, 1)
    ax_.add_patch(Rectangle((0, 0), 1, 1, color=color, lw=0))
    if dot: ax_.plot(0.5, 0.5, "o", ms=3.0, mfc="white", mec="black", mew=0.6)
def lt(x, y, txt): fig.text((x + 0.33) / W, (y + 0.055) / H, txt, fontsize=FS, ha="left", va="center")
L1, L2 = YT + 0.45, YT + 0.28
sw(0.02, L1, COL["random"]); lt(0.02, L1, "random order")
sw(1.45, L1, COL["zero"]); lt(1.45, L1, "zero-shot policy (no training on holes)")
lx = fig.add_axes([4.52 / W, L1 / H, 0.26 / W, 0.11 / H]); lx.axis("off"); lx.set_xlim(0, 1); lx.set_ylim(0, 1); lx.plot([0, 1], [0.5, 0.5], "--", color="black", lw=0.8)
lt(4.52, L1, r"$\mathrm{OPT}_{\mathrm{PG}}$ (49 on the map)")
sw(0.02, L2, COL["ft"], dot=True); lt(0.02, L2, "fine-tuned on gB and gD-ortho (bar: mean, dots: three seeds)")
sw(4.52, L2, COL["wgreedy"]); lt(4.52, L2, "greedy with visibility")
savefig(fig, "fig4_exposure_ladder")
print("overlaps:", bbox_check(fig))
import pypdfium2 as _pdfium
_w, _h = _pdfium.PdfDocument("fig4_exposure_ladder.pdf")[0].get_size(); _sc = min(6.5 / (_w / 72), 5.49 / (_h / 72))
print("pdf page %.3f x %.3f in, print scale %.4f at a height limit of 5.49 in, smallest printed text %.2f pt" % (_w / 72, _h / 72, _sc, FS * _sc))
