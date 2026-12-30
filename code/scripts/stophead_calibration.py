"""Stop heads on the frozen seed-1234 policy: guard ratio at given pass rates on the 1,819 core test polygons,
(a) thresholds read off the test set, with the read-out of the paper's stop-head table (the 13 thresholds of
    scripts/stophead_sweep.py, linear interpolation in pass rate), and exactly (smallest threshold that reaches the rate);
(b) thresholds fixed on the dev split (smallest threshold whose dev pass rate reaches the target), then the test pass
    rate and the test guard ratio at that threshold.
Inputs: eval/stopprobs_<tag>_{test,dev}_shard*.jsonl (scripts/stophead_probs.py); k99_exact of the test polygons from
the existing sweep of the small head (same frozen policy, hence the same order), of the dev polygons from --exact 1.
  python scripts/stophead_calibration.py --tags stophead_seed1234 stophead_attn_seed1234 --names "small head" "attention head" """
import sys, os, json, glob, argparse, numpy as np, pandas as pd
E = "/mnt/hdd/research/MLAG/pgagp/eval"; TAU_GRID = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]; TARGETS = [0.90, 0.95, 0.98, 0.99]

def load_probs(tag, split):
    fs = sorted(glob.glob(f"{E}/stopprobs_{tag}_{split}_shard*.jsonl")) or sorted(glob.glob(f"{E}/stopprobs_{tag}_{split}.jsonl")); assert fs, (tag, split)
    return pd.DataFrame([json.loads(l) for f in fs for l in open(f)]).drop_duplicates("hash")

def stop_at(p, thr):
    """first state j >= 1 with p_j > thr, else the cap (as in stophead_sweep.py)"""
    hit = np.where(np.asarray(p[1:]) > thr)[0]; return int(hit[0]) + 1 if len(hit) else len(p) - 1

def stops(d, thr): return np.array([stop_at(p, thr) for p in d.p])

def curve(d, thr, full=False):
    """pass rate, mean guard ratio k/OPT and, with full=True, the mean over polygons of k over the exact 99% cut (the premium of the paper is this mean minus one)"""
    k = stops(d, thr); ok = (d.k99_exact.values > 0) & (k >= d.k99_exact.values)
    out = (float(ok.mean()), float((k / d.opt_pg.values).mean()))
    return out + (float((k / np.maximum(1, d.k99_exact.values)).mean()),) if full else out

def smallest_threshold(d, target):
    """smallest threshold whose pass rate reaches the target: the pass rate is a non-decreasing step function of the threshold"""
    cand = np.unique(np.concatenate([np.asarray(p[1:]) for p in d.p])); cand = np.concatenate([[0.0], cand]); lo, hi = 0, len(cand) - 1
    if curve(d, cand[hi])[0] < target: return float("nan")
    while lo < hi:
        mid = (lo + hi) // 2
        if curve(d, cand[mid])[0] >= target: hi = mid
        else: lo = mid + 1
    return float(cand[lo])

def interp(pr, gr, target):
    for i in range(1, len(pr)):
        if pr[i - 1] < target <= pr[i]: w = (target - pr[i - 1]) / (pr[i] - pr[i - 1]); return gr[i - 1] + w * (gr[i] - gr[i - 1])
    return float("nan")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--k99_from", default="stophead_seed1234"); ap.add_argument("--out", default="stronger_probe_table.csv"); a = ap.parse_args()
    core = set(pd.read_csv(f"{E}/stage5_s1_pghops_seed1234_full_test.csv").hash)
    sw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{E}/stophead_{a.k99_from}_test_shard*.csv"))]).drop_duplicates("hash")
    dvk = load_probs(a.k99_from, "dev"); assert "k99_exact" in dvk, "run stophead_probs.py --split dev --exact 1 for the --k99_from head"
    dvk = dvk[["hash", "k99_exact", "k_cap"]].rename(columns={"k_cap": "k_cap_ref"})   # same frozen policy, hence the same order for every head
    rows = []; checks = []; per_polygon = []
    for tag, name in zip(a.tags, a.names):
        te = load_probs(tag, "test"); te = te[te.hash.isin(core)].merge(sw[["hash", "k99_exact", "k_cap"]].rename(columns={"k_cap": "k_cap_sweep"}), on="hash"); assert len(te) == len(core) == 1819, (len(te), len(core))
        assert (te.k_cap == te.k_cap_sweep).all(), "the rollouts differ from those of the sweep"
        dv = load_probs(tag, "dev"); dv = dv[dv.opt_pg > 0].drop(columns=[c for c in ("k99_exact", "cov_cap") if c in dv])
        dv = dv.merge(dvk, on="hash"); assert (dv.k_cap == dv.k_cap_ref).all() and len(dv) == (dvk.hash.isin(dv.hash)).sum(), "dev rollouts differ"
        cut = float((te.k99_exact / te.opt_pg).mean())
        if tag == a.k99_from:      # the probabilities must reproduce the sweep of the paper
            m = te.merge(sw, on="hash", suffixes=("", "_sw")); agree = np.mean([[stop_at(p, t) == kk for p, kk in zip(m.p, m[f"k_thr{t}"])] for t in TAU_GRID]); checks.append(f"{name}: stops at the 13 sweep thresholds reproduced on {100*agree:.2f}% of polygon-threshold pairs")
        assert (te.k99_exact > 0).all() and (dv.k99_exact > 0).mean() > 0.99
        grid = [curve(te, t, full=True) for t in TAU_GRID]; pr = np.array([g[0] for g in grid]); gr = np.array([g[1] for g in grid]); kr = np.array([g[2] for g in grid])
        pp = te[["file", "hash", "n", "opt_pg", "k99_exact"]].copy() if "file" in te else te[["hash", "n", "opt_pg", "k99_exact"]].copy(); pp.insert(0, "head", name)
        for tg in TARGETS:
            th_te = smallest_threshold(te, tg); p_te, g_te, x_te = curve(te, th_te, full=True) if th_te == th_te else (float("nan"),) * 3
            th_dv = smallest_threshold(dv, tg); p_dv = curve(dv, th_dv)[0] if th_dv == th_dv else float("nan"); p_td, g_td, x_td = curve(te, th_dv, full=True) if th_dv == th_dv else (float("nan"),) * 3
            pp[f"k_testread_{int(round(100*tg))}"] = stops(te, th_te); pp[f"k_devfixed_{int(round(100*tg))}"] = stops(te, th_dv)
            rows.append(dict(head=name, tag=tag, target_pass=int(round(100 * tg)), n_test=len(te), n_dev=len(dv), oracle_cut=round(cut, 3),
                             testread_interp_ratio=round(interp(pr, gr, tg), 3), testread_exact_thr=round(th_te, 5), testread_exact_pass=round(100 * p_te, 2), testread_exact_ratio=round(g_te, 3),
                             devfixed_thr=round(th_dv, 5), devfixed_dev_pass=round(100 * p_dv, 2), devfixed_test_pass=round(100 * p_td, 2), devfixed_test_ratio=round(g_td, 3),
                             premium_testread_interp_pct=round(100 * (interp(pr, kr, tg) - 1), 1), premium_testread_exact_pct=round(100 * (x_te - 1), 1), premium_devfixed_pct=round(100 * (x_td - 1), 1)))
        per_polygon.append(pp)
    t = pd.DataFrame(rows); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); print(t.drop(columns=["tag"]).to_string(index=False))
    for c in checks: print("check:", c)
    t.to_csv(f"{E}/{a.out}", index=False); print("saved", f"{E}/{a.out}")
    pd.concat(per_polygon).to_csv(f"{E}/{a.out.replace('.csv', '_per_polygon.csv')}", index=False); print("saved the stops per polygon (guards placed at each threshold; a stop passes when it is at least k99_exact)")

if __name__ == "__main__": main()
