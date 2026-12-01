exec(open("fig_common.py").read())
import matplotlib
# Figure 4: guard ratio of each placement order at six coverage targets (threshold sensitivity, Table 18,
# and the criterion-matched optimum, Table 19) as one two-panel figure.
# Print rule: the paper includes the figure at width 6.5 in (height limit 3.78 in); every text is 8 pt at that size.
import pypdfium2 as pdfium
FS = 8.0                       # the one font size of the figure (pt)
W, H = 6.5, 3.40               # design size (in); savefig crops to the ink, so the saved page is slightly smaller
mpl.rcParams.update({"font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS})

F = pd.read_csv("fig_threshold_data.csv")
x = np.arange(len(F))
xt = ["90", "95", "98", "99", "99.5", "100"]
# label text of the two pale lines is set in a darker shade of the line color, for contrast at 8 pt
COL["hopcorner"] = "#8a3a00"
LABCOL = {k: tuple(0.62 * v for v in matplotlib.colors.to_rgb(COL[k])) for k in ("reflex", "eucfps")}
# key, name in the paper, marker, marker size, line style (colors: COL in fig_common.py, unchanged)
SER = [("policy",    "learned policy",           "o", 6.0, "-"),
       ("hopcorner", "hop-FPS at a corner",      "s", 4.6, "-"),
       ("hopfps",    "hop-FPS",                  "s", 4.4, "-"),
       ("eucfps",    "Euclidean farthest-point", "D", 4.2, (0, (5, 1.5))),
       ("reflex",    "reflex-first hop-FPS",     "^", 5.4, (0, (1.1, 1.1))),
       ("random",    "random triangles",         "v", 4.0, "-"),
       ("untrained", "untrained network",        "o", 6.6, (0, (4, 2)))]

fig = plt.figure(figsize=(W, H))
PW, PH, L0, GAP, B0 = 1.97, 2.62, 0.47, 0.56, 0.52          # panel width/height, left margin, gap, bottom (in)
axes = [fig.add_axes([L0 / W, B0 / H, PW / W, PH / H]), fig.add_axes([(L0 + PW + GAP) / W, B0 / H, PW / W, PH / H])]
for ax, suf, ylab, title in [(axes[0], "opt", r"guards / full-coverage optimum  $k_t/\mathrm{OPT}_{\mathrm{PG}}$", "a) Against the full-coverage optimum"),
                             (axes[1], "ilp", r"guards / matched optimum  $k_t/k^*_t$", "b) Against the optimum at the same target")]:
    for key, lab, mk, ms, ls in SER:
        y = F[f"{key}_{suf}"].values; focal = key == "policy"
        # untrained network: open rings on a dashed line, drawn over the solid line of random triangles, whose small
        # filled triangles are drawn inside the rings, so that both of the nearly coincident series stay visible
        kw = dict(mfc="white", mec=COL[key], mew=1.0) if key in ("untrained", "hopcorner") else dict(mfc=COL[key], mec="white", mew=0.5)
        zl = 6 if focal else (4 if key == "untrained" else 3)
        ax.plot(x, y, color=COL[key], lw=2.4 if focal else (1.5 if key == "reflex" else 1.2), ls=ls, zorder=zl)
        ax.plot(x, y, ls="none", marker=mk, ms=ms, zorder=5 if key == "random" else zl, **kw)
        if focal:
            sd = F[f"{key}_{suf}_sd"].values; ax.fill_between(x, y - sd, y + sd, color=COL[key], alpha=0.18, lw=0, zorder=2)
    ax.axhline(1.0, **OPT_LS)
    ax.set_xticks(x); ax.set_xticklabels(xt)
    ax.set_ylabel(ylab, fontsize=FS); ax.tick_params(labelsize=FS)
    ax.set_title(title, loc="left", fontsize=FS, x=-0.215 if suf == "opt" else -0.20, pad=7)
    ax.margins(x=0.06)
axes[0].set_ylim(0.5, 5.2); axes[1].set_ylim(0.7, 6.2)
axes[0].set_yticks([1, 2, 3, 4, 5]); axes[1].set_yticks([1, 2, 3, 4, 5, 6])   # the ticks inside the limits, as before
# reference lines: panel a labelled under the line at the right end (no series passes there), panel b in the right margin
axes[0].text(x[-1] + 0.28, 0.95, r"$\mathrm{OPT}_{\mathrm{PG}}$", fontsize=FS, va="top", ha="right")
# one x-axis label for the two panels (same axis in both)
xc = (L0 + PW + GAP / 2) / W
fig.text(xc, 0.10 / H, "coverage target of the oracle cut (%)", ha="center", va="bottom", fontsize=FS)
# direct labels at the right ends of the lines of panel b (the vertical order of the ends is the same in panel a)
axb = axes[1]; axb.set_xlim(axes[0].get_xlim()); axb.autoscale(False); xl = axb.get_xlim()[1]
ends = {k: F[f"{k}_ilp"].values[-1] for k, *_ in SER}
order_a = sorted(ends, key=lambda k: -F[f"{k}_opt"].values[-1]); order_b = sorted(ends, key=lambda k: -ends[k])
assert order_a == order_b, (order_a, order_b)
STEP = 0.36                                                   # label pitch in y units of panel b (about 0.17 in)
ypos = {"untrained": ends["untrained"] + 0.20, "random": ends["untrained"] + 0.20 - STEP, "eucfps": ends["eucfps"],
        "policy": ends["policy"] + 0.30, "hopfps": ends["policy"] + 0.30 - STEP, "reflex": ends["policy"] + 0.30 - 2 * STEP, "hopcorner": ends["hopcorner"]}
XT = xl + 0.45                                                # left edge of the label text (data x of panel b)
for key, lab, *_ in SER:
    axb.plot([x[-1], XT - 0.08], [ends[key], ypos[key]], color=COL[key], lw=0.8, solid_capstyle="round",
             clip_on=False, zorder=1)                         # leader: from the last mark of the line to its label
    axb.text(XT, ypos[key], lab, color=LABCOL.get(key, COL[key]), fontsize=FS, va="center", ha="left",
             fontweight="bold" if key == "policy" else "normal", clip_on=False)
# direction cue, upright, in the right margin
axb.text(XT, 1.0, "matched optimum $k^*_t$", fontsize=FS, va="center", ha="left", clip_on=False)   # names the dashed line of panel b
# direction cue, upright, in the right margin
axb.text(XT, 1.75, "\u2193 fewer guards = better", fontsize=FS, color="0.35", va="center", ha="left", clip_on=False)
savefig(fig, "fig8_threshold_sensitivity")

# ---- checks: overlaps, saved page size, print scale, smallest printed font ----
print("overlaps:", bbox_check(fig))
pg = pdfium.PdfDocument("fig8_threshold_sensitivity.pdf")[0]; w, h = pg.get_width() / 72, pg.get_height() / 72
scale = min(6.5 / w, 3.78 / h)
sizes = sorted({round(t.get_fontsize(), 3) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()})
print(f"pdf page {w:.4f} x {h:.4f} in, print scale {scale:.4f}, font sizes {sizes}, smallest printed {min(sizes) * scale:.3f} pt")
assert min(sizes) * scale >= 8.0 and len(sizes) <= 3
print("matched optimum in units of OPT_PG:", ", ".join(f"{t}%: {v:.2f}" for t, v in zip(xt, F.ilp_over_opt)))
