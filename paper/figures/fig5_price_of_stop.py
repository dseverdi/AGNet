exec(open("fig_common.py", encoding="utf-8").read())
from decimal import Decimal, ROUND_HALF_UP
def rhu(v, nd):
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
# Figure 5 (price of the stop), simplified layout. All plotted values are read from
# fig2_data.csv, the data file written by the previous version of this figure (fig2.py).
# x = pass rate (share of the 1,819 test polygons with coverage >= 0.99), y = guard ratio k/OPT_PG.
F = pd.read_csv(f"{DATA}/fig2_data.csv")
# The stored data file lacks the 200-epoch own stop of seed 44. It is computed here exactly as in fig2.py.
if not ((F.series == "policy own stop, 200 ep") & (F.x == "seed 44")).any():
    fn = "policy_s1_pghops_seed44_test.csv"
    d44 = clean_core(pd.read_csv(f"{DATA}/{fn}"), load_traindev_hashes())
    assert len(d44) == 1819
    add = [dict(figure="fig2", panel="", series="policy own stop, 200 ep", x="seed 44", value=(d44.k_greedy / d44.opt_pg).mean(), n=1819, stat="mean k_greedy/opt_pg", source_file=fn, source_column="k_greedy, opt_pg"),
           dict(figure="fig2", panel="", series="policy own stop, 200 ep", x="seed 44", value=(d44.cov_greedy >= 0.99).mean(), n=1819, stat="gate: share cov_greedy >= 0.99", source_file=fn, source_column="cov_greedy")]
    F = pd.concat([F, pd.DataFrame(add)], ignore_index=True)
    F.to_csv("fig2_data.csv", index=False)

def series_xy(name):
    d = F[F.series == name]
    k = d[~d.stat.str.startswith("gate")].set_index("x").value
    g = d[d.stat.str.startswith("gate")].set_index("x").value
    assert len(k) == len(g) and len(k) > 0, name
    return np.array([(100 * g[i], k[i]) for i in k.index]), list(k.index)

def one(name):
    xy, _ = series_xy(name)
    assert len(xy) == 1, name
    return tuple(xy[0])

curves = {s: series_xy(f"stop head seed {s}") for s in [1234, 11, 22]}
P400, _ = series_xy("policy own stop, 400 ep")
P200, _ = series_xy("policy own stop, 200 ep")
assert len(P400) == 5 and len(P200) == 5
TAU1, TAU999 = one("reward tau = 1.0"), one("reward tau = 0.999")
RHO10, RHO1 = one("reward rho = 10"), one("reward rho = 1")
RM = one("REMOVE action")
RF = one("REINFORCE objective in place of the preference loss")
CS = one("covered fraction in state (positive control)")
CS2 = one("covered fraction in state + tau = 0.999, unscaled (positive control)")
CS3 = one("covered fraction in state + tau = 0.999, scaled (positive control)")
oracle = F[F.series == "oracle cut at 99%"].value.item()
single = F[F.series == "Stage 5: cut at 99% + removal"].value.item()

FS = 7   # the saved page is about 5.46 in wide and is included at 0.42 of the text height, a print scale of about 1.19, so 7 pt prints above 8 pt
plt.rcParams.update({"axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS})   # tick and axis labels at the same size as the annotations
fig, ax = plt.subplots(figsize=(HALFW + 0.5, 3.6))
ax.plot([33, 100], [1.0, 1.0], **OPT_LS)
# stop-head curves: seed 1234 is the line, the band is the range of the three seeds at each pass rate
# (each curve interpolated linearly in pass rate, as for the stop-head rows of the stopping-rule table)
lo_x = max(curves[k][0][:, 0].min() for k in curves); hi_x = min(curves[k][0][:, 0].max() for k in curves)
GX = np.linspace(max(lo_x, 33), hi_x, 600)
for k in curves: assert np.all(np.diff(curves[k][0][:, 0]) > 0), k
GI = np.array([np.interp(GX, curves[k][0][:, 0], curves[k][0][:, 1]) for k in [1234, 11, 22]])
ax.fill_between(GX, GI.min(axis=0), GI.max(axis=0), color=COL["stophead"], alpha=0.22, lw=0, zorder=2,
                label="range of seeds 1234, 11 and 22")
print("band: pass-rate range", round(float(GX[0]), 2), round(float(hi_x), 2), "max width", round(float((GI.max(axis=0) - GI.min(axis=0)).max()), 3),
      "width at 90/95/98/99:", [round(float(np.ptp([np.interp(q, curves[k][0][:, 0], curves[k][0][:, 1]) for k in curves])), 3) for q in (90, 95, 98, 99)])
c, labs = curves[1234]
ax.plot(c[:, 0], c[:, 1], "-", color=COL["stophead"], lw=1.8, zorder=3, label="stop head, seed 1234")
SHOW = {"theta=0.5": (0, 6, "center", "bottom"), "theta=0.9": (4, -5, "left", "top"),
        "theta=0.99": (7, 0, "left", "center"), "theta=0.999": (7, 0, "left", "center")}
for (x, y), lab in zip(c, labs):
    if lab not in SHOW: continue
    dx, dy, ha, va = SHOW[lab]
    ax.plot(x, y, "o", color=COL["stophead"], ms=3.6, mec="white", mew=0.5, zorder=4)
    ax.annotate("θ = " + lab.split("=")[1], (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=FS, ha=ha, va=va, color=COL["stophead"])
# own stop of the main policy
ax.plot(P200[:, 0], P200[:, 1], "o", color=COL["policy200"], ms=6, mec="white", mew=0.6, zorder=5,
        label="own stop, 200 epochs (5 seeds)")
ax.plot(P400[:, 0], P400[:, 1], "o", color=COL["policy"], ms=6, mec="white", mew=0.6, zorder=5,
        label="own stop, 400 epochs (5 seeds)")
# runs with changed training (seed 1234), one marker, labelled directly
CH = [(TAU1, "τ = 1.0", (-7, 2, "right", "center")), (TAU999, "τ = 0.999", (-7, 1, "right", "center")),
      (RHO10, "ρ = 10", (-7, 0, "right", "center")), (RHO1, "ρ = 1", (0, -10, "center", "top")),
      (RF, "REINFORCE", (0, 7, "center", "bottom")), (RM, "removal action", (4, -11, "center", "top"))]
for i, (p, lab, (dx, dy, ha, va)) in enumerate(CH):
    ax.plot(*p, "D", color=COL["tau"], ms=5.5, mec="white", mew=0.6, zorder=6,
            label="changed reward, objective or action space" if i == 0 else None)
    ax.annotate(lab, p, xytext=(dx, dy), textcoords="offset points", fontsize=FS, ha=ha, va=va, color=COL["tau"])
# positive control (covered fraction as input, seed 1234)
PC = [(CS, "unscaled input, τ = 0.99", (70.5, 1.285, "right", "bottom"), True),
      (CS2, "unscaled input, τ = 0.999", (-7, -3, "right", "top"), False),
      (CS3, "scaled input, τ = 0.999", (9, -5, "left", "top"), False)]
for i, (p, lab, (dx, dy, ha, va), arrow) in enumerate(PC):
    ax.plot(*p, "s", color=COL["covstate"], ms=5.5, mec="white", mew=0.6, zorder=6,
            label="positive control (covered fraction as input)" if i == 0 else None)
    ax.annotate(lab, p, xytext=(dx, dy), textcoords="data" if arrow else "offset points", fontsize=FS, ha=ha, va=va, color=COL["covstate"],
                arrowprops=dict(arrowstyle="-", color=COL["covstate"], lw=0.6, shrinkA=1, shrinkB=4) if arrow else None)
# stopping rules that use one visibility query (pass rate 100% by construction)
ax.plot(100, oracle, "*", color="black", ms=10, zorder=6, clip_on=False)
ax.plot(100, single, "*", mfc="white", mec="black", mew=1.0, ms=10, zorder=6, clip_on=False)
ax.annotate(f"oracle cut, {rhu(oracle, 3)}", (100, oracle), xytext=(8, 0), textcoords="offset points", fontsize=FS, ha="left", va="center")
ax.annotate(f"single-query inference, {rhu(single, 3)}", (100, single), xytext=(8, -2), textcoords="offset points", fontsize=FS, ha="left", va="center")
ax.set_xlabel("pass rate (%)")
ax.set_ylabel(r"guard ratio $k/\mathrm{OPT}_{\mathrm{PG}}$")
ax.set_xlim(33, 127); ax.set_ylim(0.88, 2.3)
ax.set_xticks([40, 50, 60, 70, 80, 90, 100]); ax.spines["bottom"].set_bounds(33, 100)
ax.annotate("", xy=(117, 1.62), xytext=(107, 1.86), arrowprops=dict(arrowstyle="->", color="0.4", lw=0.9))
ax.text(106.5, 1.875, "better", fontsize=FS, color="0.4", ha="left", va="bottom")
h, l = ax.get_legend_handles_labels()
order = [l.index(x) for x in ["stop head, seed 1234", "range of seeds 1234, 11 and 22", "own stop, 200 epochs (5 seeds)", "own stop, 400 epochs (5 seeds)", "changed reward, objective or action space", "positive control (covered fraction as input)"]]
ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=FS, handletextpad=0.5,
          borderaxespad=0.2, labelspacing=0.4)
savefig(fig, "fig2_price_of_stop")
print("overlaps:", bbox_check(fig))

import pypdfium2 as _pdfium
_w, _h = _pdfium.PdfDocument("fig2_price_of_stop.pdf")[0].get_size(); _sc = min(6.5 / (_w / 72), 0.42 * 9.0 / (_h / 72))
print("pdf page %.3f x %.3f in, print scale %.4f, smallest printed text %.2f pt" % (_w / 72, _h / 72, _sc, FS * _sc))
