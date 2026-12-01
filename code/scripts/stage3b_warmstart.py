"""Stage 3b: does the policy speed up the EXACT solver? Time-to-proven-optimum of the iterative witness ILP on the FULL
candidate set (lattice + vertices), exact coverage 1.0, Gurobi (MIPGap 0, fixed threads), four arms per polygon:
  cold        : 1000 cached witnesses, no incumbent.
  warm_policy : + witnesses sampled in the policy's uncovered region; MIP start = policy guards completed to full coverage.
                Arm time includes policy inference and the completion.
  warm_random : control. Same recipe with the ILP solution on a random candidate subset of the proposal size (its own
                iterative ILP time included).
  twostage    : iterative ILP on the policy's proposals first (fast), then the full-candidate ILP seeded with all
                witnesses found so far and the proposal solution as MIP start. Arm time includes both stages.
Arms run in random order per polygon. Output: $PGAGP_CACHE/eval/stage3b_<split><tag>.csv, one row per polygon with
k_<arm>, secs_<arm>, iters_<arm>, status_<arm>, start_k_<arm>; k must agree across arms (all are exact optima over the
same candidate set).
  python scripts/stage3b_warmstart.py --split test --proposals <pkl> --procs 12 --threads 1 --stride 5"""
import sys, os, time, csv, pickle, argparse, glob, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import shapely
from shapely.ops import unary_union
from pgagp.config import DATASET_PATH, CACHE
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.discvis import build, poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.eval.baselines import complete_exact

def _witness_points(O, R, it, tol):
    pts = []
    for g in [g for g in getattr(R, "geoms", [R]) if g.area > tol * O.area]:
        pts.append(g.representative_point()); mn = g.bounds; rng = np.random.default_rng(it)
        p = rng.uniform(mn[:2], mn[2:], size=(40, 2)); m = shapely.contains_xy(g, p[:, 0], p[:, 1]); pts += [shapely.Point(q) for q in p[m][:3]]
    return pts

def _cols(O, xy, rows, pts):
    cols = []
    for w in pts:
        vw = O.visibility_polygon(w.x, w.y)
        cols.append(shapely.dwithin(vw, shapely.points(xy[rows]), 1e-9 * O.scale) if vw is not None else np.zeros(len(rows), bool))
    return np.stack(cols, axis=1) if cols else np.zeros((len(rows), 0), bool)

def grb_cover(A, start_mask, threads, time_limit):
    import gurobipy as gp
    env = gp.Env(params={"OutputFlag": 0, "Threads": threads, "MIPGap": 0.0, "TimeLimit": time_limit, "Seed": 0}); m = gp.Model(env=env)
    B = A[:, A.any(axis=0)]; B = np.unique(B, axis=1); n = B.shape[0]
    x = m.addMVar(n, vtype="B"); m.addConstr(B.T.astype(float) @ x >= 1); m.setObjective(x.sum(), gp.GRB.MINIMIZE)
    if start_mask is not None: x.Start = start_mask.astype(float)
    m.optimize(); st = "optimal" if m.Status == gp.GRB.OPTIMAL else f"status{m.Status}"
    sol = np.flatnonzero(x.X > 0.5) if m.SolCount > 0 else np.array([], int); m.dispose(); env.dispose()
    return sol, st

def iterative_exact(O, xy, vis, rows, extra_pts, start_rows, threads, time_limit, max_iter, tol):
    """Iterative witness ILP restricted to candidate `rows`. Returns dict(chosen, k, iters, status, witness_pts, secs)."""
    t0 = time.time(); rows = np.asarray(rows); A = vis[rows].copy(); pts_all = list(extra_pts)
    if pts_all: A = np.hstack([A, _cols(O, xy, rows, pts_all)])
    start = None
    if start_rows is not None:
        pos = {int(r): i for i, r in enumerate(rows)}; start = np.zeros(len(rows), bool)
        for r in start_rows: start[pos[int(r)]] = True
    chosen, status = [], ""
    for it in range(1, max_iter + 1):
        idx, status = grb_cover(A, start, threads, time_limit)
        if status != "optimal": return dict(chosen=[], k=-1, iters=it, status=status, witness_pts=pts_all, secs=time.time() - t0)
        chosen = rows[idx]
        U = unary_union([O.visibility_polygon(*xy[i]) for i in chosen]).intersection(O.S); R = O.S.difference(U); cov = 1.0 - R.area / O.area
        if cov >= 1 - tol: return dict(chosen=chosen.tolist(), k=len(chosen), iters=it, status="optimal", witness_pts=pts_all, secs=time.time() - t0)
        pts = _witness_points(O, R, it, tol)
        if not pts: return dict(chosen=chosen.tolist(), k=len(chosen), iters=it, status="optimal", witness_pts=pts_all, secs=time.time() - t0)
        pts_all += pts; A = np.hstack([A, _cols(O, xy, rows, pts)])
    return dict(chosen=chosen.tolist(), k=len(chosen), iters=max_iter, status="max_iter", witness_pts=pts_all, secs=time.time() - t0)

def one(args):
    path, pr, threads, tl, max_iter, tol, seed = args; t0 = time.time()
    try:
        P = read_pol(path); h = poly_hash(P); O = VisibilityOracle(P); d = build(P, level=3, M=1000, seed=0); vis, xy, ctri = d["vis"], d["cand_xy"], d["cand_tri"]
        allrows = np.arange(len(xy)); verts = np.flatnonzero(ctri < 0); lat = np.flatnonzero(ctri >= 0)
        S = list(pr["greedy_rows"]); prop_rows = sorted(set(pr["sample_rows"]) | set(S) | set(verts.tolist())); m_lat = len(set(prop_rows) - set(verts.tolist()))
        rand_rows = sorted(set(verts.tolist()) | set(np.random.default_rng(0).choice(lat, size=min(m_lat, len(lat)), replace=False).tolist()))
        out = dict(file=os.path.basename(path), hash=h, n=P.n_total, holes=len(P.holes), opt_pg=pr["opt_pg"], n_cand=len(xy), n_prop=len(prop_rows), infer_secs=round(pr["infer_secs"], 4))
        arms = ["cold", "warm_policy", "warm_random", "twostage"]; np.random.default_rng(seed + len(h)).shuffle(arms); out["arm_order"] = "|".join(arms)
        for arm in arms:
            t = time.time(); extra, start, pre = [], None, 0.0
            if arm == "warm_policy":
                U = unary_union([O.visibility_polygon(*xy[i]) for i in S]).intersection(O.S); R = O.S.difference(U)
                extra = _witness_points(O, R, 0, tol); start = complete_exact(O, xy, S, vis, tol=1e-9); pre = pr["infer_secs"]
            elif arm == "warm_random":
                r0 = iterative_exact(O, xy, vis, rand_rows, [], None, threads, tl, max_iter, tol)
                if r0["status"] != "optimal": out.update({f"k_{arm}": -1, f"secs_{arm}": -1, f"iters_{arm}": -1, f"status_{arm}": "control_" + r0["status"], f"start_k_{arm}": -1}); continue
                extra, start = r0["witness_pts"], r0["chosen"]
            elif arm == "twostage":
                r0 = iterative_exact(O, xy, vis, prop_rows, [], None, threads, tl, max_iter, tol); pre = pr["infer_secs"]
                if r0["status"] != "optimal": out.update({f"k_{arm}": -1, f"secs_{arm}": -1, f"iters_{arm}": -1, f"status_{arm}": "stage1_" + r0["status"], f"start_k_{arm}": -1}); continue
                extra, start = r0["witness_pts"], r0["chosen"]
            r = iterative_exact(O, xy, vis, allrows, extra, start, threads, tl, max_iter, tol)
            out.update({f"k_{arm}": r["k"], f"secs_{arm}": round(time.time() - t + pre, 3), f"iters_{arm}": r["iters"], f"status_{arm}": r["status"], f"start_k_{arm}": (len(start) if start is not None else -1), f"n_extra_w_{arm}": len(extra)})
        out["secs_total"] = round(time.time() - t0, 1); out["error"] = ""; return out
    except Exception as e:
        return dict(file=os.path.basename(path), error=repr(e)[:200], secs_total=round(time.time() - t0, 1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--proposals", required=True); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--threads", type=int, default=1); ap.add_argument("--time_limit", type=float, default=600); ap.add_argument("--max_iter", type=int, default=60); ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--stride", type=int, default=1); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max_n", type=int, default=0); ap.add_argument("--tag", default=""); ap.add_argument("--core_only", type=int, default=1); a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from build_discvis import EXTRA
    files = EXTRA.get(a.split) or sorted(glob.glob(str(DATASET_PATH / a.split / "*.pol")))
    props = pickle.load(open(a.proposals, "rb")); byname = {v["name"]: v for v in props.values()}
    CORE = {"rand", "random", "randsimple", "simple", "min"}
    jobs = [(f, byname[os.path.basename(f)[:-4]]) for f in files if os.path.basename(f)[:-4] in byname]
    jobs = [j for j in jobs if j[1]["opt_pg"] > 0 and (not a.core_only or os.path.basename(j[0]).split("-")[0] in CORE)]
    jobs = sorted(jobs, key=lambda j: j[0])[::a.stride]
    if a.max_n: jobs = [j for j in jobs if j[1]["n"] <= a.max_n]
    if a.limit: jobs = jobs[:a.limit]
    jobs = [(f, pr, a.threads, a.time_limit, a.max_iter, a.tol, i) for i, (f, pr) in enumerate(jobs)]
    out = CACHE / "eval" / f"stage3b_{a.split}{a.tag}.csv"; rows = []; t0 = time.time()
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            rows.append(r)
            if i % 20 == 0: print(f"{i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("file", "hash", "n"), k))
    with open(out, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["file"]))
    ok = [r for r in rows if not r.get("error")]; print("done", len(rows), "errors", len(rows) - len(ok), "->", out, flush=True)
    for arm in ["cold", "warm_policy", "warm_random", "twostage"]:
        v = [r for r in ok if r.get(f"status_{arm}") == "optimal"]
        if v: print(arm, "n", len(v), "median secs", round(float(np.median([r[f"secs_{arm}"] for r in v])), 2), "k==cold", sum(r[f"k_{arm}"] == r["k_cold"] for r in v), flush=True)
