"""OPT at 99% WITNESS coverage over the policy's own candidate set (level-3 lattice + corners, M=1000 witnesses) on the
stride-5 test subsample T370: a criterion-matched reference for the oracle-cut ratios of Table 2 / Table 18.
Partial set cover ILP (HiGHS via scipy.milp): min sum x_i  s.t.  y_j <= sum_{i sees j} x_i,  sum_j w_j y_j >= ceil(t * sum_j w_j).
Also the full witness cover (t = 1). Output: $PGAGP_CACHE/eval/partial_cover_T370.csv"""
import sys, os, time, csv, argparse, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix, hstack, vstack, identity, csr_matrix
from pgagp.data.graph_dataset import GraphDataset
from pgagp.config import CACHE

def partial_cover(V, t, time_limit):
    A = V.astype(bool); A = A[:, A.any(0)]                       # coverable witnesses only
    cols, w = np.unique(A, axis=1, return_counts=True)           # merge identical witness columns, keep weights
    A = cols; n, m = A.shape; W = w.sum()
    if t >= 1.0:
        res = milp(c=np.ones(n), constraints=LinearConstraint(csc_matrix(A.T.astype(float)), lb=np.ones(m), ub=np.inf),
                   integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": time_limit, "disp": False})
        return (int((res.x > 0.5).sum()) if res.x is not None else -1), ("optimal" if res.status == 0 else f"status{res.status}")
    # variables: x (n), y (m)
    c = np.concatenate([np.ones(n), np.zeros(m)])
    C1 = hstack([csr_matrix(-A.T.astype(float)), identity(m, format="csr")])          # y_j - sum_i A_ij x_i <= 0
    C2 = csr_matrix(np.concatenate([np.zeros(n), w.astype(float)])[None, :])          # sum w_j y_j >= t * W
    cons = [LinearConstraint(C1, lb=-np.inf, ub=0.0), LinearConstraint(C2, lb=float(np.ceil(t * W - 1e-9)), ub=np.inf)]
    res = milp(c=c, constraints=cons, integrality=np.ones(n + m), bounds=Bounds(0, 1), options={"time_limit": time_limit, "disp": False})
    return (int((res.x[:n] > 0.5).sum()) if res.x is not None else -1), ("optimal" if res.status == 0 else f"status{res.status}")

def one(j):
    g = DS[j]; V = g.vis_all(); V = V[g.T * g.G:] if VERTEX_ONLY else V; t0 = time.time(); out = dict(name=g.name, n=g.n, T=g.T, opt_pg=g.opt_pg, fam=g.name.split("-")[0], rows=V.shape[0], M=V.shape[1])
    for t, key in [(0.99, "k99"), (0.995, "k995"), (0.98, "k98"), (0.95, "k95"), (0.90, "k90"), (1.0, "k100")]:
        k, st = partial_cover(V, t, TL); out[key] = k; out[key + "_status"] = st
    out["secs"] = round(time.time() - t0, 1); return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--stride", type=int, default=5); ap.add_argument("--procs", type=int, default=10); ap.add_argument("--time_limit", type=float, default=300); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--vertex_only", type=int, default=0); a = ap.parse_args()
    DS = GraphDataset(a.split, level=3); TL = a.time_limit; VERTEX_ONLY = bool(a.vertex_only)
    sel = sorted(range(len(DS)), key=lambda j: DS[j].name)[::a.stride]; sel = [j for j in sel if DS[j].opt_pg > 0]
    if a.limit: sel = sel[:a.limit]
    import multiprocessing as mp; rows = []; t0 = time.time()
    with mp.Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, sel)):
            rows.append(r)
            if i % 20 == 0: print(f"{i}/{len(sel)} {time.time()-t0:.0f}s last {r['name']} k99={r['k99']} k100={r['k100']} opt={r['opt_pg']} {r['secs']}s", flush=True)
    out = CACHE / "eval" / (f"partial_cover_T{len(sel)}_vertices.csv" if VERTEX_ONLY else f"partial_cover_T{len(sel)}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["name"]))
    print("done", len(rows), "->", out)
