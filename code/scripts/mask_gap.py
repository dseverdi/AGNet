"""Design-choice audit: the candidate-set floor under the policy's one-guard-per-triangle rule.
Exact minimum cover over (triangle, position) pairs -- the six interior candidates of each triangle and its three corners,
a corner appearing once per incident triangle -- with at most one guard per triangle, and exact full coverage by the
iterative witness ILP (same procedure as candidate_gap.py). Also reports, for the unrestricted optimum over the same nine
positions and for witness greedy, whether the chosen guards admit an assignment to distinct triangles containing them
(i.e. whether they obey the rule), via maximum bipartite matching.
Usage: python scripts/mask_gap.py --split test --stride 5 --procs 10   ->  $PGAGP_CACHE/eval/mask_gap_<split>.csv"""
import sys, os, glob, time, argparse, csv, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from pgagp.config import DATASET_PATH, CACHE
from pgagp.geometry.polygon import read_pol, read_agsol_sol
from pgagp.geometry.triangulate import triangulate
from pgagp.oracle.discvis import build, greedy, poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.eval.baselines import ilp_cover_exact

def pair_rows(P, d):
    tg = triangulate(P); T = len(tg.tris); G = len(d["cand_bary"])
    assert int(d["n_tris"]) == T and d["cand_tri"][: T * G].reshape(T, -1)[:, 0].tolist() == list(range(T))
    V = d["cand_xy"][T * G:]; key = {(round(float(x), 9), round(float(y), 9)): i for i, (x, y) in enumerate(V)}
    rows, tri = [], []
    for t, tv in enumerate(tg.tris):
        for g in range(G): rows.append(t * G + g); tri.append(t)
        for x, y in tg.points[tv]: rows.append(T * G + key[(round(float(x), 9), round(float(y), 9))]); tri.append(t)
    return np.array(rows), np.array(tri), T

def masked_milp(A, tri, T, time_limit, presolve):
    n = A.shape[0]; cov = LinearConstraint(csc_matrix(A.T.astype(np.float64)), lb=np.ones(A.shape[1]), ub=np.inf)
    M = csr_matrix((np.ones(n), (tri, np.arange(n))), shape=(T, n)); one = LinearConstraint(M, lb=-np.inf, ub=np.ones(T))
    return milp(c=np.ones(n), constraints=[cov, one], integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": time_limit, "disp": False, "presolve": presolve})

def masked_cover(A_full, tri, T, time_limit):
    keep = A_full.any(axis=0); A = np.unique(A_full[:, keep], axis=1)
    res = [r for r in (masked_milp(A, tri, T, time_limit, False), masked_milp(A, tri, T, time_limit, True)) if r.x is not None]
    if not res: return None, "fail"
    best = min(res, key=lambda r: int((r.x > 0.5).sum())); return np.flatnonzero(best.x > 0.5), ("optimal" if best.status == 0 else f"status{best.status}")

def masked_exact(O, xy, vis, rows, tri, T, time_limit=120, max_iter=30, tol=1e-7):
    import shapely
    from shapely.ops import unary_union
    A = vis[rows].copy(); cov = 0.0; status = ""
    for it in range(1, max_iter + 1):
        idx, status = masked_cover(A, tri, T, time_limit)
        if idx is None or len(idx) == 0: return dict(k=-1, iters=it, cov=0.0, status="fail")
        chosen = rows[idx]
        U = unary_union([O.visibility_polygon(*xy[i]) for i in chosen]).intersection(O.S); R = O.S.difference(U); cov = 1.0 - R.area / O.area
        patches = [g for g in getattr(R, "geoms", [R]) if g.area > tol * O.area]
        if cov >= 1 - tol or not patches: return dict(k=len(idx), iters=it, cov=cov, status=status)
        new = []
        for g in patches:
            new.append(g.representative_point()); mn = g.bounds; rng = np.random.default_rng(it)
            pts = rng.uniform(mn[:2], mn[2:], size=(40, 2)); m = shapely.contains_xy(g, pts[:, 0], pts[:, 1]); new += [shapely.Point(p) for p in pts[m][:3]]
        cols = []
        for w in new:
            vw = O.visibility_polygon(w.x, w.y)
            cols.append(shapely.dwithin(vw, shapely.points(xy[rows]), 1e-9 * O.scale) if vw is not None else np.zeros(len(rows), bool))
        A = np.hstack([A, np.stack(cols, axis=1)])
    return dict(k=len(idx), iters=max_iter, cov=cov, status="max_iter")

def obeys_rule(chosen, rows, tri, T):
    """True iff the chosen cache rows can be assigned to distinct triangles that contain them."""
    if len(chosen) == 0: return True
    ch = list(chosen); r_i, c_i = [], []
    for gi, cr in enumerate(ch):
        for t in tri[rows == cr]: r_i.append(gi); c_i.append(t)
    B = csr_matrix((np.ones(len(r_i)), (r_i, c_i)), shape=(len(ch), T))
    return int((maximum_bipartite_matching(B, perm_type="column") >= 0).sum()) == len(ch)

def one(args):
    f, split = args; t0 = time.time()
    try:
        P = read_pol(f); h = poly_hash(P); O = VisibilityOracle(P)
        sol = CACHE / "agsol" / split / f"{h}.sol"; opt_pg = len(read_agsol_sol(str(sol))) if sol.exists() else -1
        d = build(P, level=3, M=1000, seed=0); vis, xy = d["vis"], d["cand_xy"]
        rows, tri, T = pair_rows(P, d); urows = np.unique(rows)
        out = dict(file=os.path.basename(f), hash=h, n=P.n_total, opt_pg=opt_pg, T=T)
        r = masked_exact(O, xy, vis, rows, tri, T); out.update(ilp_mask=r["k"], ilp_mask_it=r["iters"], ilp_mask_cov=round(r["cov"], 6), ilp_mask_status=r["status"])
        u = ilp_cover_exact(O, xy, vis, urows, time_limit=120); out.update(ilp_free=u["k"], ilp_free_cov=round(u["cov"], 6), ilp_free_obeys=int(obeys_rule(u["chosen"], rows, tri, T)))
        g = [urows[i] for i in greedy(vis[urows])]; W = vis[np.array(g)]; covw = np.cumsum(W, 0).astype(bool).mean(1) if len(g) else np.zeros(0)
        k99 = int(np.argmax(covw >= 0.99)) + 1 if (covw >= 0.99).any() else len(g)
        out.update(greedy_k=len(g), greedy_obeys=int(obeys_rule(g, rows, tri, T)), greedy99_k=k99, greedy99_obeys=int(obeys_rule(g[:k99], rows, tri, T)))
        out["secs"] = round(time.time() - t0, 1); out["error"] = ""; return out
    except Exception as e:
        return dict(file=os.path.basename(f), error=repr(e)[:200], secs=round(time.time() - t0, 1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--stride", type=int, default=5); ap.add_argument("--procs", type=int, default=10); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    files = sorted(glob.glob(str(DATASET_PATH / a.split / "*.pol")))[::a.stride]
    if a.limit: files = files[:a.limit]
    t0 = time.time(); res = []
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, [(f, a.split) for f in files])):
            res.append(r)
            if i % 25 == 0: print(f"{i}/{len(files)} {time.time()-t0:.0f}s", flush=True)
    keys = max(res, key=len).keys(); p = CACHE / "eval" / f"mask_gap_{a.split}{'' if a.limit == 0 else '_smoke'}.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(keys)); w.writeheader(); w.writerows(sorted(res, key=lambda r: r["file"]))
    ok = [r for r in res if not r.get("error") and r["opt_pg"] > 0]
    import statistics as S
    print(f"done {len(res)} ({len(res)-len(ok)} errors/unlabelled) in {time.time()-t0:.0f}s -> {p}")
    print(f"  mask {S.mean(r['ilp_mask']/r['opt_pg'] for r in ok):.3f}  free {S.mean(r['ilp_free']/r['opt_pg'] for r in ok):.3f}  mask>free on {sum(r['ilp_mask']>r['ilp_free'] for r in ok)}  free obeys {sum(r['ilp_free_obeys'] for r in ok)}/{len(ok)}  greedy obeys {sum(r['greedy_obeys'] for r in ok)}  greedy99 obeys {sum(r['greedy99_obeys'] for r in ok)}")
