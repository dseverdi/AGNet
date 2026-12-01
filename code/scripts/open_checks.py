"""Three checks asked for by the reviewers of v161 (no training).
A. Hand-crafted orderings with the guard at a corner of the chosen triangle (reflex corner of the polygon if there is one,
   otherwise the corner with the largest angle; a corner already used is skipped) -> open_checks_corner_T366.csv
B. Exact (area) coverage of the matched-optimum sets at 99% witness coverage -> open_checks_matched_T366.csv
C. Exact coverage of Fisk's colouring on the one polygon whose witness coverage is below 1.
T <split>: the four orderings (hop and Euclidean farthest-point, guard at the centroid candidate or at a corner) at six witness targets, split = test|large|salzburg.
D test: exact 99% and 100% cut followed by removal for the corner variants.
  python scripts/open_checks.py A|B|C|T <split>|D test"""
import sys, os, csv, time, numpy as np, pandas as pd; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.visibility import VisibilityOracle
from geo_baselines import fps, tri_area, vertex_rows_xy, match_rows, reflex_points, fisk, prefix_metrics, CEN
E = str(CACHE / "eval") + "/"; T366 = set(pd.read_csv(E + "stage5_s1_pghops_seed1234_test.csv")["name"])
DS = GraphDataset("test", level=3); SEL = [j for j in sorted(range(len(DS)), key=lambda j: DS[j].name)[::5] if DS[j].opt_pg > 0 and DS[j].name in T366]
def row_xy(g):
    xy = g.position_xy(); G = g.G; m = {}
    for t in range(g.T):
        for p in range(G): m[t * G + p] = xy[t, p]
        for j in range(3): m[int(g.corner_rows[t, j])] = xy[t, G + j]
    return m
def corner_seq(g, order, reflex_rows):
    tv = g.tri_verts; used = set(); seq = []
    for t in order:
        a = tv[t]; ang = []
        for j in range(3):
            u, v = a[(j + 1) % 3] - a[j], a[(j + 2) % 3] - a[j]; ang.append(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30), -1, 1)))
        cand = [(int(g.corner_rows[t, j]) in reflex_rows, ang[j], int(g.corner_rows[t, j])) for j in range(3) if int(g.corner_rows[t, j]) not in used]
        if cand: r = max(cand)[2]; used.add(r)
        else: r = t * g.G + CEN
        seq.append(r)
    return seq
def job_A(j):
    g = DS[j]; V = g.vis_all(); P = read_pol(str(DATASET_PATH / "test" / (g.name + ".pol"))); vr, vxy = vertex_rows_xy(g)
    rx = set(match_rows(reflex_points(P), vr, vxy)); area = tri_area(g.tri_verts); hop = g.hops.astype(float); hop[hop > 60000] = 1e4
    oh = fps(hop, int(np.argmin(hop.max(1))), area); D = np.linalg.norm(g.centroids[:, None, :] - g.centroids[None, :, :], axis=-1); oe = fps(D, int(np.argmin(D.max(1))), area)
    out = dict(name=g.name, n=g.n, opt_pg=g.opt_pg, n_reflex=len(rx))
    for nm, s in [("hopfps_centroid", [t * g.G + CEN for t in oh]), ("hopfps_corner", corner_seq(g, oh, rx)), ("eucfps_centroid", [t * g.G + CEN for t in oe]), ("eucfps_corner", corner_seq(g, oe, rx))]:
        m = prefix_metrics(V, s, 1, 0.5); out[nm + "_k99"] = m["k_at_099"]; out[nm + "_k100"] = m["k_at_100"]; out[nm + "_reached100"] = m["reached100"]
    return out
def job_B(j):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import csr_matrix, hstack, identity
    g = DS[j]; V = g.vis_all().astype(bool); keep = V.any(0); A = V[:, keep]; cols, w = np.unique(A, axis=1, return_counts=True); n, m = cols.shape; M = V.shape[1]
    need = float(np.ceil(0.99 * M - 1e-9)) - float((~keep).sum() * 0)      # target counts all M witnesses, as in partial_cover_opt.py (coverable ones carry the weight)
    c = np.concatenate([np.ones(n), np.zeros(m)]); C1 = hstack([csr_matrix(-cols.T.astype(float)), identity(m, format="csr")]); C2 = csr_matrix(np.concatenate([np.zeros(n), w.astype(float)])[None, :])
    res = milp(c=c, constraints=[LinearConstraint(C1, lb=-np.inf, ub=0.0), LinearConstraint(C2, lb=float(np.ceil(0.99 * w.sum() - 1e-9)), ub=np.inf)], integrality=np.ones(n + m), bounds=Bounds(0, 1), options={"time_limit": 300, "disp": False})
    rows = np.flatnonzero(res.x[:n] > 0.5); P = read_pol(str(DATASET_PATH / "test" / (g.name + ".pol"))); O = VisibilityOracle(P); xy = row_xy(g)
    return dict(name=g.name, n=g.n, opt_pg=g.opt_pg, k99=len(rows), status=int(res.status), wit_cov=float(V[rows].any(0).mean()), exact_cov=float(O.coverage(np.array([xy[int(r)] for r in rows]))))

TARGETS = [0.90, 0.95, 0.98, 0.99, 0.995, 1.0]
def k_at(V, seq):
    covd = np.zeros(V.shape[1], bool); cov = []
    for r in seq: covd |= V[r]; cov.append(covd.mean())
    cov = np.array(cov); return [int(np.argmax(cov >= t - 1e-12)) + 1 if (cov >= t - 1e-12).any() else len(cov) for t in TARGETS]
def orders(g, split):
    V = g.vis_all(); P = read_pol(str(DATASET_PATH / split / (g.name + ".pol"))); vr, vxy = vertex_rows_xy(g)
    rx = set(match_rows(reflex_points(P), vr, vxy)); area = tri_area(g.tri_verts); hop = g.hops.astype(float); hop[hop > 60000] = 1e4
    oh = fps(hop, int(np.argmin(hop.max(1))), area); D = np.linalg.norm(g.centroids[:, None, :] - g.centroids[None, :, :], axis=-1); oe = fps(D, int(np.argmin(D.max(1))), area)
    return V, P, {"hopfps_centroid": [t * g.G + CEN for t in oh], "hopfps_corner": corner_seq(g, oh, rx), "eucfps_centroid": [t * g.G + CEN for t in oe], "eucfps_corner": corner_seq(g, oe, rx)}
def job_T(a):
    split, j = a; g = DSX[j]; V, P, sq = orders(g, split); out = dict(name=g.name, n=g.n, holes=g.holes, opt_pg=g.opt_pg, fam=g.name.split("-")[0].split("_")[0])
    for nm, s_ in sq.items():
        for t, k in zip(TARGETS, k_at(V, s_)): out[f"{nm}_k{t}"] = k
    return out
def job_D(a):
    from stage5_split import Vis, vis_stop, reverse_delete, cov_of
    split, j = a; g = DSX[j]; V, P, sq = orders(g, split); O = VisibilityOracle(P); m = row_xy(g); xy = np.array([m[r] for r in range(len(m))]); out = dict(name=g.name, n=g.n, opt_pg=g.opt_pg)
    for nm in ("hopfps_corner", "eucfps_corner"):
        vis = Vis(O, xy)
        for tag, tgt in (("vs99", 0.99), ("vs100", 1.0)):
            ch, comp = vis_stop(vis, sq[nm], O, xy, V, tgt); rm = reverse_delete(vis, ch, O); out[f"{nm}_{tag}_k"] = len(ch); out[f"{nm}_{tag}_completed"] = int(comp); out[f"{nm}_{tag}rm_k"] = len(rm); out[f"{nm}_{tag}rm_cov"] = round(cov_of(vis, rm, O), 6)
    return out
if __name__ == "__main__":
    mode = sys.argv[1]; import multiprocessing as mp; t0 = time.time()
    if mode in ("T", "D"):
        split = sys.argv[2]; CORE = {"rand", "random", "randsimple", "simple", "min"}
        DSX = DS if split == "test" else GraphDataset(split, level=3)
        sel = SEL if split == "test" else [j for j in range(len(DSX)) if DSX[j].opt_pg > 0 and (split != "large" or DSX[j].name.split("-")[0] in CORE)]
        rows = []
        with mp.Pool(12) as pool:
            for i, r in enumerate(pool.imap_unordered(job_T if mode == "T" else job_D, [(split, j) for j in sel])):
                rows.append(r)
                if i % 60 == 0: print(i, len(sel), round(time.time() - t0), flush=True)
        fn = f"open_checks_{'targets' if mode == 'T' else 'cutrm'}_{split}.csv"; pd.DataFrame(sorted(rows, key=lambda r: r["name"])).to_csv(E + fn, index=False); print("done", len(rows), fn, round(time.time() - t0)); sys.exit(0)
    if mode == "C":
        j = [j for j in range(len(DS)) if DS[j].name == "randsimple-500-15"][0]; g = DS[j]; P = read_pol(str(DATASET_PATH / "test" / (g.name + ".pol"))); fp = fisk(P); vr, vxy = vertex_rows_xy(g)
        fr = sorted(set(match_rows(fp, vr, vxy))); d = np.sqrt(((fp[:, None, :] - vxy[None, :, :]) ** 2).sum(-1).min(1)); O = VisibilityOracle(P); V = g.vis_all()
        print("fisk points", len(fp), "matched rows", len(fr), "max match dist", d.max(), "witness cov", V[fr].any(0).mean(), "exact cov of fisk points", O.coverage(fp), "exact cov of matched rows", O.coverage(vxy[np.searchsorted(vr, fr)]))
        W = O.sees  # per-witness check with the oracle itself is not available here without witnesses; report only coverages
        sys.exit(0)
    job, fn = (job_A, "open_checks_corner_T366.csv") if mode == "A" else (job_B, "open_checks_matched_T366.csv"); rows = []
    with mp.Pool(12) as pool:
        for i, r in enumerate(pool.imap_unordered(job, SEL)):
            rows.append(r)
            if i % 60 == 0: print(i, len(SEL), round(time.time() - t0), flush=True)
    pd.DataFrame(sorted(rows, key=lambda r: r["name"])).to_csv(E + fn, index=False); print("done", len(rows), fn, round(time.time() - t0))
