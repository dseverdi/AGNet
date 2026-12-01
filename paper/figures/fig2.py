exec(open("fig_common.py").read())
# Fig 2 (central): price of the stop. x = pass rate at 99% coverage (share of the 1,819 test polygons with cov >= 0.99), y = guard ratio k/OPT_PG.
TD = load_traindev_hashes()
THR = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
rows = []
def own_stop(fn, series, seed):
    d = clean_core(pd.read_csv(f"{DATA}/{fn}"), TD)
    g, k = (d.cov_greedy >= 0.99).mean(), (d.k_greedy / d.opt_pg).mean()
    rows.append(dict(figure="fig2", panel="", series=series, x=f"seed {seed}", value=k, n=1819, stat="mean k_greedy/opt_pg", source_file=fn, source_column="k_greedy, opt_pg"))
    rows.append(dict(figure="fig2", panel="", series=series, x=f"seed {seed}", value=g, n=1819, stat="gate: share cov_greedy >= 0.99", source_file=fn, source_column="cov_greedy"))
    return 100 * g, k
curves = {}
for s in [1234, 11, 22]:
    fn = f"stophead_seed{s}_test.csv"; d = clean_core(pd.read_csv(f"{DATA}/{fn}"), TD)
    pts = []
    for t in THR:
        g, k = (d[f"cov_thr{t}"] >= 0.99).mean(), (d[f"k_thr{t}"] / d.opt_pg).mean()
        pts.append((100 * g, k))
        rows.append(dict(figure="fig2", panel="", series=f"stop head seed {s}", x=f"theta={t}", value=k, n=1819, stat="mean k_thr/opt_pg", source_file=fn, source_column=f"k_thr{t}, opt_pg"))
        rows.append(dict(figure="fig2", panel="", series=f"stop head seed {s}", x=f"theta={t}", value=g, n=1819, stat="gate: share cov_thr >= 0.99", source_file=fn, source_column=f"cov_thr{t}"))
    curves[s] = np.array(pts)
    if s == 1234:
        oracle = (d.k99_exact / d.opt_pg).mean()
        rows.append(dict(figure="fig2", panel="", series="oracle cut at 99%", x="gate 100% by construction", value=oracle, n=1819, stat="mean k99_exact/opt_pg", source_file=fn, source_column="k99_exact, opt_pg"))
P400 = [own_stop(f"policy_s1_pghops_seed{s}_e400_test.csv", "policy own stop, 400 ep", s) for s in [1234, 11, 22, 33, 44]]
P200 = [own_stop(f"policy_s1_pghops_seed{s}_test.csv", "policy own stop, 200 ep", s) for s in [1234, 11, 22, 33]]
TAU1 = own_stop("policy_s1_pghops_tau1_seed1234_test.csv", "reward tau = 1.0", 1234)
TAU999 = own_stop("policy_s1_pghops_tau999_seed1234_test.csv", "reward tau = 0.999", 1234)
RM = own_stop("policy_hopsrm_seed1234_test.csv", "REMOVE action", 1234)
CS = own_stop("policy_covstate_seed1234_test.csv", "covered fraction in state (positive control)", 1234)
CS2 = own_stop("policy_covstate_tau999_seed1234_test.csv", "covered fraction in state + tau = 0.999, unscaled (positive control)", 1234)
CS3 = own_stop("policy_covstate_tau999_scaled_seed1234_test.csv", "covered fraction in state + tau = 0.999, scaled (positive control)", 1234)
RF = own_stop("policy_reinforce_seed1234_test.csv", "REINFORCE objective in place of the preference loss", 1234)
S5 = pd.read_csv(f"{DATA}/stage5_main_fullcore1819_by_n.csv"); S5 = S5[S5.iloc[:, 0] == "all"]
stage5 = S5.vs99rm.item(); assert int(S5.N.item()) == 1819
rows.append(dict(figure="fig2", panel="", series="Stage 5: cut at 99% + removal", x="gate 100% by construction", value=stage5, n=1819, stat="mean k/opt_pg", source_file="stage5_main_fullcore1819_by_n.csv", source_column="vs99rm (row 'all')"))

fig, ax = plt.subplots(figsize=(HALFW + 0.5, 4.0))
ax.axhline(1.0, **OPT_LS)
ax.text(1.5, 1.012, r"$\mathrm{OPT}_{\mathrm{PG}}$", fontsize=6, va="bottom", ha="left")
# stop-head curves
for s, lw, al, ls, lab in [(11, 1.0, 0.6, "--", "stop head, seed 11 (dashed)"), (22, 1.0, 0.6, ":", "stop head, seed 22 (dotted)"), (1234, 1.6, 1.0, "-", "calibrated stop head on the frozen 200-ep policy, seed 1234 (θ labelled)")]:
    c = curves[s]
    ax.plot(c[:, 0], c[:, 1], ls, color=COL["stophead"], lw=lw, alpha=al, zorder=2, label=lab)
    ax.plot(c[:, 0], c[:, 1], "o", color=COL["stophead"], ms=2.5 if s != 1234 else 3.2, alpha=al, zorder=3, mec="white", mew=0.4)
c = curves[1234]
OFF = {0.2: (0, -6, "center", "top"), 0.5: (0, 6, "center", "bottom"), 0.7: (-5, 7, "right", "bottom"), 0.9: (5, -4, "left", "top"),
       0.95: (6, -3, "left", "top"), 0.98: (7, 3, "left", "bottom"), 0.99: (7, -1, "left", "center"), 0.995: (7, -1, "left", "center"), 0.999: (7, 0, "left", "center")}
for t, (x, y) in zip(THR, c):
    if t not in OFF: continue
    dx, dy, ha, va = OFF[t]
    ax.annotate(f"θ={t:g}", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6, ha=ha, va=va, color=COL["stophead"])
# own-stop points
ax.plot([p[0] for p in P400], [p[1] for p in P400], "o", color=COL["policy"], ms=6, mec="white", mew=0.6, zorder=5, label="policy's own stop, 400 ep (5 seeds)")
ax.plot([p[0] for p in P200], [p[1] for p in P200], "o", color=COL["policy200"], ms=6, mec="white", mew=0.6, zorder=5, label="policy's own stop, 200 ep (4 seeds)")
ax.plot(*TAU1, "D", color=COL["tau"], ms=5.5, mec="white", mew=0.6, zorder=5, label="reward change: τ = 1.0 / τ = 0.999 (own stop)")
ax.plot(*TAU999, "D", color=COL["tau"], ms=5.5, mec="white", mew=0.6, zorder=5)
ax.plot(*RM, "^", color=COL["remove"], ms=6, mec="white", mew=0.6, zorder=5, label="REMOVE action (own stop)")
ax.plot(*RF, "P", color=COL["untrained"], ms=6.5, mec="white", mew=0.6, zorder=5, label="REINFORCE objective instead of the preference loss (own stop)")
ax.plot(*CS, "s", color=COL["covstate"], ms=5.5, mec="white", mew=0.6, zorder=5, label="covered fraction in the state (own stop)")
ax.plot(*CS2, "s", mfc="white", mec=COL["covstate"], mew=1.0, ms=5.5, zorder=5, label="covered fraction + τ = 0.999: unscaled (open) / scaled (black edge)")
ax.plot(*CS3, "s", color=COL["covstate"], mec="black", mew=0.8, ms=6, zorder=6)
ax.plot(100, oracle, "*", color=COL["oracle"], ms=10, zorder=6, label="oracle cut at 99% (one coverage check)")
ax.plot(100, stage5, "*", mfc="white", mec=COL["stage5"], mew=1.0, ms=10, zorder=6, label="cut at 99% + removal (single-query inference)")
ax.annotate("τ = 1.0", TAU1, xytext=(-6, 2), textcoords="offset points", fontsize=6, ha="right", color=COL["tau"])
ax.annotate("τ = 0.999", TAU999, xytext=(-6, 0), textcoords="offset points", fontsize=6, ha="right", va="center", color=COL["tau"])
ax.annotate("cov + τ = 0.999", CS2, xytext=(-6, -5), textcoords="offset points", fontsize=6, ha="right", va="top", color=COL["covstate"])
ax.annotate("scaled cov + τ = 0.999", CS3, xytext=(9, -4), textcoords="offset points", fontsize=6, ha="left", va="top", color=COL["covstate"])
ax.annotate("REINFORCE", RF, xytext=(0, 7), textcoords="offset points", fontsize=6, ha="center", va="bottom", color=COL["untrained"])
ax.annotate("REMOVE", RM, xytext=(0, -7), textcoords="offset points", fontsize=6, ha="center", va="top", color=COL["remove"])
ax.annotate(f"oracle cut {rhu(oracle, 3)}", (100, oracle), xytext=(8, 0), textcoords="offset points", fontsize=6, ha="left", va="center")
ax.annotate(f"cut + removal {rhu(stage5, 3)}", (100, stage5), xytext=(8, 0), textcoords="offset points", fontsize=6, ha="left", va="center")
ax.set_xlabel(r"pass rate: polygons with $\mathrm{cov} \geq 0.99$ (%)   (1,819 test polygons)")
ax.set_ylabel(r"guard ratio $k/\mathrm{OPT}_{\mathrm{PG}}$")
ax.set_xlim(0, 113); ax.set_ylim(0.82, 2.3)
ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.spines["bottom"].set_bounds(0, 100)
ax.text(0.015, 0.975, "↓ fewer guards, → more polygons covered = better", transform=ax.transAxes, fontsize=6, color="0.35", va="top")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.95), frameon=False, fontsize=6, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.35)
savefig(fig, "fig2_price_of_stop")
write_data(rows, "fig2_data.csv")
print("overlaps:", bbox_check(fig))
print("oracle", round(oracle, 4), "stage5", stage5, "P400", np.round(P400, 3).tolist(), "P200", np.round(P200, 3).tolist(), "tau1", np.round(TAU1, 3), "tau999", np.round(TAU999, 3), "RM", np.round(RM, 3), "CS", np.round(CS, 3), "CS2", np.round(CS2, 3), "CS3", np.round(CS3, 3), "RF", np.round(RF, 3))
