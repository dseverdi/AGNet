
"""Score exported vertex orders (an LSTM pointer network over the vertex coordinates, .pol vertex indices) under the protocol of the paper:
own stop with exact CGAL coverage on the 1,819 core test polygons; oracle cut at 99% / 100% witness coverage along
the no-EOS permutation (witness cache of the policy, corner rows); ratios against certified OPT_VG and OPT_PG.
  python scripts/eval_vertex_orders.py <orders.json> <out.csv>"""
import sys, os, json, csv, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.visibility import VisibilityOracle
orders = json.load(open(sys.argv[1]))["results"]; out = sys.argv[2]
core = set(json.load(open("/tmp/core_hashes.json")))
optvg = {r["hash"]: int(r["k_exact"]) for r in csv.DictReader(open(CACHE / "eval" / "optvg_test.csv")) if r["status"] == "optimal"}
ds = GraphDataset("test", level=3)
sel370 = set(j for j in sorted(range(len(ds)), key=lambda j: ds[j].name)[::5] if ds[j].opt_pg > 0 and ds[j].name.split("-")[0] in {"rand","random","randsimple","simple","min"})
rows = []; t0 = time.time(); bad = 0
for j, g in enumerate(ds.graphs):
    if g.opt_pg <= 0 or g.hash not in core or g.name not in orders: continue
    P = read_pol(str(DATASET_PATH / "test" / (g.name + ".pol"))); pts = P.all_points()
    pxy = g.position_xy(); cxy = pxy[:, g.G:, :].reshape(-1, 2); crow = g.corner_rows.reshape(-1)
    scale = max(1.0, float(np.abs(pts).max()))
    def row_of(v):   # nearest triangle corner to the .pol vertex (coordinates agree to ~1e-9 after de-normalisation)
        d = np.abs(cxy - pts[v]).sum(1); i = int(d.argmin()); return int(crow[i]) if d[i] <= 1e-6 * scale else None
    o = orders[g.name]; own = o["own"]; perm = o["perm"]
    r_own = [row_of(v) for v in own]; r_perm = [row_of(v) for v in perm]
    if any(r is None for r in r_own + r_perm): bad += 1; continue
    O = VisibilityOracle(P); cov_own = O.coverage(np.array([pts[v] for v in own], dtype=np.float64)) if own else 0.0
    A = g.vis_all(); M = g.M; covered = np.zeros(M, dtype=bool); k99 = k100 = -1; cov_tr = []
    for i, r in enumerate(r_perm):
        covered |= A[r]; c = covered.sum() / M; cov_tr.append(c)
        if k99 < 0 and c >= 0.99: k99 = i + 1
        if k100 < 0 and c >= 1.0 - 1e-12: k100 = i + 1
    # witness coverage of the own-stop prefix (for comparison with the exact value)
    cw = np.zeros(M, dtype=bool)
    for r in r_own: cw |= A[r]
    rows.append(dict(file=g.name, hash=g.hash, n=g.n, T=g.T, fam=g.name.split("-")[0], in_T370=int(j in sel370), opt_pg=g.opt_pg, opt_vg_exact=optvg.get(g.hash, -1),
                     k_own=len(own), cov_own_exact=round(float(cov_own), 6), cov_own_witness=round(float(cw.sum() / M), 4), k_perm=len(perm), k_at_099=k99, k_at_100=k100, cov_perm_final=round(float(cov_tr[-1]) if cov_tr else 0.0, 4)))
    if len(rows) % 200 == 0: print(len(rows), f"{time.time()-t0:.0f}s", flush=True)
with open(out, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("rows", len(rows), "unmapped", bad, "->", out)
R = rows; lab = [r for r in R if r["opt_vg_exact"] > 0]
def mean(f, S): return float(np.mean([f(r) for r in S]))
print("own stop (1,819, exact): k/OPT_VG %.3f k/OPT_PG %.3f pass %.3f cov %.4f" % (mean(lambda r: r["k_own"]/r["opt_vg_exact"], lab), mean(lambda r: r["k_own"]/r["opt_pg"], lab), mean(lambda r: r["cov_own_exact"] >= 0.99, R), mean(lambda r: r["cov_own_exact"], R)))
S = [r for r in lab if r["in_T370"] and r["k_at_099"] > 0]
print("T370 witness cut (N=%d): k99/OPT_VG %.3f k99/OPT_PG %.3f; k100/OPT_VG %.3f (reached100 %.3f)" % (len(S), mean(lambda r: r["k_at_099"]/r["opt_vg_exact"], S), mean(lambda r: r["k_at_099"]/r["opt_pg"], S), mean(lambda r: (r["k_at_100"] if r["k_at_100"] > 0 else r["k_perm"])/r["opt_vg_exact"], S), mean(lambda r: r["k_at_100"] > 0, S)))
