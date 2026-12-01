"""Classical baselines on the disc-vis cache: greedy set cover and exact set-cover ILP (HiGHS via scipy.milp)
over a candidate subset, plus a 'complete to full coverage' step with the exact oracle."""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix
from ..oracle.discvis import greedy

ILP_STATS = {"solves": 0, "disagree": 0}

def _milp_cover(A: np.ndarray, time_limit: float, presolve: bool):
    m = A.shape[1]; n = A.shape[0]
    return milp(c=np.ones(n), constraints=LinearConstraint(csc_matrix(A.T.astype(np.float64)), lb=np.ones(m), ub=np.inf),
                integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": time_limit, "disp": False, "presolve": presolve})

def ilp_cover(vis: np.ndarray, rows=None, time_limit: float = 60.0) -> tuple:
    """Minimum number of candidate rows (from `rows`, default all) covering every witness column that is coverable.
    Solved twice with HiGHS, presolve off and on, keeping the smaller cover: HiGHS presolve (scipy 1.13.1) was observed to
    return a suboptimal cover with a zero-gap 'optimal' certificate (AGPIL train rand-172-40: 27 vs 26). Both solutions are
    feasible covers, so the minimum is valid. ILP_STATS counts solves and presolve disagreements. Returns (chosen, status)."""
    rows = np.arange(vis.shape[0]) if rows is None else np.asarray(rows)
    A = vis[rows]; cov_cols = A.any(axis=0); A = A[:, cov_cols]
    A = np.unique(A, axis=1)                    # drop duplicate witness columns
    res = [r for r in (_milp_cover(A, time_limit, False), _milp_cover(A, time_limit, True)) if r.x is not None]
    if not res: return [], "fail"
    ks = [int((r.x > 0.5).sum()) for r in res]; ILP_STATS["solves"] += 1
    if len(ks) == 2 and ks[0] != ks[1]: ILP_STATS["disagree"] += 1
    best = res[int(np.argmin(ks))]
    chosen = rows[np.flatnonzero(best.x > 0.5)]
    return chosen.tolist(), ("optimal" if best.status == 0 else f"status{best.status}")

def complete_exact(oracle, xy: np.ndarray, chosen: list, vis: np.ndarray, tol: float = 1e-9) -> list:
    """If the chosen set does not cover the polygon exactly (witness-based solution), add greedy candidates until
    exact coverage ~1 (uses exact oracle for the check, witness gain for the pick; falls back to uncovered-area
    representative points scored by the oracle)."""
    chosen = list(chosen)
    while oracle.coverage(xy[chosen]) < 1 - tol:
        from shapely.ops import unary_union
        U = unary_union([oracle.visibility_polygon(*xy[i]) for i in chosen]).intersection(oracle.S); R = oracle.S.difference(U)
        rp = max(getattr(R, "geoms", [R]), key=lambda g: g.area).representative_point()
        # best candidate seeing that point (exact), tie-break by witness gain
        covered = vis[chosen].any(axis=0) if chosen else np.zeros(vis.shape[1], bool)
        import shapely
        vr = oracle.visibility_polygon(rp.x, rp.y)          # symmetry: candidates inside vis(rp) see rp
        if vr is None: break
        mask = shapely.dwithin(vr, shapely.points(xy), 1e-9 * oracle.scale); mask[chosen] = False   # vertices lie ON the boundary of vis(rp)
        seers = np.flatnonzero(mask).tolist()
        if not seers: break
        chosen.append(max(seers, key=lambda i: (vis[i] & ~covered).sum()))
    return chosen


def ilp_cover_exact(oracle, xy: np.ndarray, vis: np.ndarray, rows=None, time_limit: float = 120.0, max_iter: int = 30, tol: float = 1e-7) -> dict:
    """Minimum cover by candidates in `rows` with EXACT full coverage (AGSol's AGPFC step on a fixed candidate set):
    witness ILP -> exact uncovered region -> add witnesses (representative points of every uncovered patch) -> repeat.
    Visibility of new witnesses uses symmetry: candidates inside vis(w) see w (one CGAL query per new witness).
    Returns dict(chosen, k, iters, cov, status)."""
    import shapely
    from shapely.ops import unary_union
    rows = np.arange(len(xy)) if rows is None else np.asarray(rows)
    A = vis[rows].copy(); status = ""
    for it in range(1, max_iter + 1):
        idx, status = ilp_cover(A, None, time_limit=time_limit)
        chosen = rows[np.asarray(idx, dtype=int)]
        if len(chosen) == 0: return dict(chosen=[], k=0, iters=it, cov=0.0, status="fail")
        U = unary_union([oracle.visibility_polygon(*xy[i]) for i in chosen]).intersection(oracle.S); R = oracle.S.difference(U)
        cov = 1.0 - R.area / oracle.area
        if cov >= 1 - tol: return dict(chosen=chosen.tolist(), k=len(chosen), iters=it, cov=cov, status=status)
        patches = [g for g in getattr(R, "geoms", [R]) if g.area > tol * oracle.area]
        if not patches: return dict(chosen=chosen.tolist(), k=len(chosen), iters=it, cov=cov, status=status)
        new = []
        for g in patches:                       # a few points per patch: representative point + sampled interior points
            new.append(g.representative_point())
            mn = g.bounds; rng = np.random.default_rng(it)
            pts = rng.uniform(mn[:2], mn[2:], size=(40, 2)); m = shapely.contains_xy(g, pts[:, 0], pts[:, 1]); new += [shapely.Point(p) for p in pts[m][:3]]
        cols = []
        for w in new:
            vw = oracle.visibility_polygon(w.x, w.y)
            cols.append(shapely.dwithin(vw, shapely.points(xy[rows]), 1e-9 * oracle.scale) if vw is not None else np.zeros(len(rows), bool))
        A = np.hstack([A, np.stack(cols, axis=1)])
    return dict(chosen=chosen.tolist(), k=len(chosen), iters=max_iter, cov=cov, status="max_iter")
