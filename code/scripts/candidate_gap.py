"""Candidate-gap table: per polygon, OPT_PG (AGSol), OPT_VG (AGPIL .solution) and the EXACT minimum cover restricted to
(i) polygon vertices [must equal OPT_VG], (ii) barycentric triangle candidates at each level, (iii) vertices+triangles,
via the iterative witness ILP (AGSol's AGPFC step on a fixed candidate set). Also greedy-on-witnesses completed exactly.
Output: $PGAGP_CACHE/eval/candidate_gap_<split>.csv"""
import sys, os, glob, time, argparse, csv, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from pgagp.config import DATASET_PATH, CACHE
from pgagp.geometry.polygon import read_pol, read_solution_vertex, read_agsol_sol
from pgagp.oracle.discvis import build, greedy, poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.eval.baselines import ilp_cover_exact, complete_exact

def one(args):
    f, split, levels = args; t = time.time()
    try:
        P = read_pol(f); h = poly_hash(P); O = VisibilityOracle(P)
        sol = CACHE / "agsol" / split / f"{h}.sol"; opt_pg = len(read_agsol_sol(str(sol))) if sol.exists() else -1
        vsol = f[:-4] + ".solution"; opt_vg = len(read_solution_vertex(vsol)) if os.path.exists(vsol) else -1
        out = dict(file=os.path.basename(f), hash=h, n=P.n_total, holes=len(P.holes), opt_pg=opt_pg, opt_vg=opt_vg)
        for li, level in enumerate(levels):
            d = build(P, level=level, M=1000, seed=0); vis, xy, ctri = d["vis"], d["cand_xy"], d["cand_tri"]; out["n_tris"] = int(d["n_tris"])
            subsets = {f"tri{level}": np.flatnonzero(ctri >= 0), f"both{level}": None}
            if li == 0: subsets = {"vert": np.flatnonzero(ctri < 0), **subsets}
            for name, rows in subsets.items():
                r = ilp_cover_exact(O, xy, vis, rows, time_limit=120); out[f"ilp_{name}"] = r["k"]; out[f"ilp_{name}_it"] = r["iters"]; out[f"ilp_{name}_cov"] = round(r["cov"], 6)
                rr = np.arange(len(xy)) if rows is None else rows
                g = [rr[i] for i in greedy(vis[rr])]; out[f"greedyw_{name}"] = len(g); g = complete_exact(O, xy, g, vis, tol=1e-7); out[f"greedy_{name}"] = len(g)
        out["secs"] = round(time.time() - t, 1); out["error"] = ""; return out
    except Exception as e:
        return dict(file=os.path.basename(f), error=repr(e)[:200], secs=round(time.time() - t, 1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--levels", type=int, nargs="+", default=[3])
    ap.add_argument("--procs", type=int, default=10); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--stride", type=int, default=1); ap.add_argument("--tag", default=""); a = ap.parse_args()
    files = sorted(glob.glob(str(DATASET_PATH / a.split / "*.pol")))[::a.stride]
    if a.limit: files = files[:a.limit]
    t0 = time.time(); rows = []
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, [(f, a.split, a.levels) for f in files])):
            rows.append(r)
            if i % 50 == 0: print(f"{i}/{len(files)} {time.time()-t0:.0f}s", flush=True)
    keys = max(rows, key=len).keys(); (CACHE / "eval").mkdir(exist_ok=True)
    out = CACHE / "eval" / f"candidate_gap_{a.split}{a.tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(keys)); w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["file"]))
    ok = [r for r in rows if not r.get("error")]; lab = [r for r in ok if r["opt_pg"] > 0 and r["opt_vg"] > 0]
    print(f"done {len(rows)} ({len(rows)-len(ok)} errors) in {time.time()-t0:.0f}s -> {out}")
    import statistics as S
    print(f"  {len(lab)} labelled; OPT_VG/OPT_PG mean {S.mean(r['opt_vg']/r['opt_pg'] for r in lab):.3f}; vertex exact ILP == OPT_VG on {sum(r['ilp_vert']==r['opt_vg'] for r in lab)}/{len(lab)}")
    for k in [k for k in keys if (k.startswith("ilp_") or k.startswith("greedy_")) and not k.endswith(("_it", "_cov"))]:
        print(f"  {k:12s} mean k/OPT_PG {S.mean(r[k]/r['opt_pg'] for r in lab):.3f}   == OPT_PG on {sum(r[k]==r['opt_pg'] for r in lab)}/{len(lab)}   <= OPT_PG+1 on {sum(r[k]<=r['opt_pg']+1 for r in lab)}   < OPT_VG on {sum(r[k]<r['opt_vg'] for r in lab)}   cov<1 on {sum(r.get(k+'_cov',1)<1-1e-6 for r in lab)}")
