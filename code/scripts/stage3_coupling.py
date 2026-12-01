"""Stage 3 cost-quality table at EXACT coverage. Per polygon (CPU pool):
  policy      : policy greedy set (no visibility at inference; exact coverage measured)
  policy+fix  : policy set + exact completion (one reverse-visibility query + coverage check per added guard)
  ilp_prop    : iterative witness ILP restricted to policy proposals (greedy U K samples) U polygon vertices
  ilp_rand    : control - vertices U random lattice rows, same count as the policy proposals
  ilp_full    : iterative witness ILP on the full L3 candidate set (lattice + vertices)
  ilp_vert    : iterative witness ILP on vertices only
  agsol       : k and wall time from the AGSol label CSV
Times: measured wall time of each step; methods that need candidate visibility rows are charged
n_candidates x t_cand, with t_cand measured per polygon (visibility polygon + witness test on 20 random candidates).
  python scripts/stage3_coupling.py --split test --proposals <pkl> [--procs 10 --methods policy fix ilp_prop ilp_full ilp_vert]"""
import sys, os, time, argparse, csv, pickle, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from pgagp.config import DATASET_PATH, CACHE
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.discvis import build, poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.eval.baselines import ilp_cover_exact, complete_exact
A = None
def t_cand(O, xy, W, m=20, seed=0):
    import shapely
    idx = np.random.default_rng(seed).choice(len(xy), size=min(m, len(xy)), replace=False); t = time.time()
    for i in idx:
        vp = O.visibility_polygon(*xy[i])
        if vp is not None: shapely.dwithin(vp, shapely.points(W), 1e-9 * O.scale)
    return (time.time() - t) / len(idx)
def one(args):
    path, pr, methods, tl, max_iter, tol = args; t0 = time.time()
    try:
        P = read_pol(path); h = poly_hash(P); O = VisibilityOracle(P); d = build(P, level=3, M=1000, seed=0); vis, xy, ctri = d["vis"], d["cand_xy"], d["cand_tri"]
        out = dict(file=os.path.basename(path), hash=h, n=P.n_total, holes=len(P.holes), opt_pg=pr["opt_pg"], n_cand=len(xy), infer_secs=round(pr["infer_secs"], 4))
        tc = t_cand(O, xy, d["witnesses"]); out["t_cand"] = round(tc, 5)
        S = list(pr["greedy_rows"])
        if "policy" in methods:
            t = time.time(); out["policy_k"] = len(S); out["policy_cov"] = round(O.coverage(xy[S]), 6); out["policy_secs"] = round(pr["infer_secs"] + time.time() - t, 3)
        if "fix" in methods:
            t = time.time(); F = complete_exact(O, xy, S, vis, tol=1e-7); out["fix_k"] = len(F); out["fix_cov"] = round(O.coverage(xy[F]), 6); out["fix_secs"] = round(pr["infer_secs"] + time.time() - t, 3)
        verts = np.flatnonzero(ctri < 0)
        prop_rows = sorted(set(pr["sample_rows"]) | set(S) | set(verts.tolist())); lat = np.flatnonzero(ctri >= 0); m_lat = len(set(prop_rows) - set(verts.tolist()))
        rand_rows = sorted(set(verts.tolist()) | set(np.random.default_rng(0).choice(lat, size=min(m_lat, len(lat)), replace=False).tolist()))   # control: same size, random lattice rows
        for name, rows in [("ilp_prop", prop_rows), ("ilp_rand", rand_rows), ("ilp_full", None), ("ilp_vert", verts)]:
            if name not in methods: continue
            nr = len(xy) if rows is None else len(rows); t = time.time()
            r = ilp_cover_exact(O, xy, vis, None if rows is None else np.asarray(rows), time_limit=tl, max_iter=max_iter, tol=tol)
            out[f"{name}_k"] = r["k"]; out[f"{name}_cov"] = round(r["cov"], 6); out[f"{name}_iters"] = r["iters"]; out[f"{name}_status"] = r["status"]; out[f"{name}_ncand"] = nr
            out[f"{name}_secs"] = round(time.time() - t + nr * tc + (pr["infer_secs"] if name == "ilp_prop" else 0), 3)
        out["secs"] = round(time.time() - t0, 1); out["error"] = ""; return out
    except Exception as e:
        return dict(file=os.path.basename(path), error=repr(e)[:200], secs=round(time.time() - t0, 1))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--proposals", required=True); ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--methods", nargs="+", default=["policy", "fix", "ilp_prop", "ilp_rand", "ilp_full", "ilp_vert"]); ap.add_argument("--time_limit", type=float, default=120); ap.add_argument("--max_iter", type=int, default=30); ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--tag", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max_n", type=int, default=0); a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from build_discvis import EXTRA
    files = EXTRA.get(a.split) or sorted(__import__("glob").glob(str(DATASET_PATH / a.split / "*.pol")))
    props = pickle.load(open(a.proposals, "rb")); byname = {v["name"]: v for v in props.values()}
    jobs = [(f, byname[os.path.basename(f)[:-4]], a.methods, a.time_limit, a.max_iter, a.tol) for f in files if os.path.basename(f)[:-4] in byname]
    jobs = [j for j in jobs if a.max_n <= 0 or j[1]["n"] <= a.max_n]
    jobs.sort(key=lambda j: -j[1]["T"])                      # largest first for load balance
    if a.limit: jobs = jobs[:a.limit]
    lab = {}
    lp = CACHE / "agsol" / f"labels_{a.split}.csv"
    if lp.exists(): lab = {r["hash"]: r for r in csv.DictReader(open(lp))}
    out_p = CACHE / "eval" / f"stage3_{a.split}{a.tag}.csv"; rows = []; t0 = time.time()
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, jobs)):
            L = lab.get(r.get("hash"), {}); r["agsol_k"] = L.get("k_pg", ""); r["agsol_secs"] = L.get("secs", ""); r["agsol_status"] = L.get("status", ""); rows.append(r)
            if i % 20 == 0 or i == len(jobs) - 1:
                keys = []; [keys.append(k) for rr in rows for k in rr if k not in keys]
                with open(out_p, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
                print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    print("done ->", out_p)
