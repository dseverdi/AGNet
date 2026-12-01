"""Exact vertex-guard optimum for every polygon of a split (iterative witness ILP on the vertex candidates, exact CGAL
coverage check). Writes $PGAGP_CACHE/optvg/<split>/<hash>.vsol (line: k then 0-based polygon vertex indices) and
$PGAGP_CACHE/eval/optvg_<split>.csv (file, hash, n, holes, k_exact, cov, iters, status, k_label, agree, secs)."""
import sys, os, glob, time, argparse, csv, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from pathlib import Path
from pgagp.config import DATASET_PATH, CACHE
from pgagp.geometry.polygon import read_pol, read_solution_vertex
from pgagp.oracle.discvis import build, poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.eval.baselines import ilp_cover_exact
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from build_discvis import EXTRA

def one(args):
    f, split, tl, tol, mi = args; t = time.time()
    from pgagp.eval import baselines as B; B.ILP_STATS.update(solves=0, disagree=0)
    try:
        P = read_pol(f); h = poly_hash(P); d = build(P, level=3, M=1000, seed=0); O = VisibilityOracle(P); xy, vis, ctri = d["cand_xy"], d["vis"], d["cand_tri"]
        vrows = np.flatnonzero(ctri < 0); r = ilp_cover_exact(O, xy, vis, vrows, time_limit=tl, max_iter=mi, tol=tol)
        pts = P.all_points(); vidx = sorted(int(np.argmin(np.hypot(*(pts - xy[i]).T))) for i in r["chosen"])
        out = CACHE / "optvg" / split / f"{h}.vsol"; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(f"{len(vidx)} " + " ".join(map(str, vidx)) + "\n")
        vs = f[:-4] + ".solution"; kl = len(read_solution_vertex(vs)) if os.path.exists(vs) else -1
        ok = r["cov"] >= 1 - 1e-6 and r["status"] == "optimal"
        return dict(file=f, hash=h, n=P.n_total, holes=len(P.holes), k_exact=r["k"], cov=round(r["cov"], 7), iters=r["iters"], status=r["status"] if r["cov"] >= 1 - max(tol, 1e-9) else "notconverged", k_label=kl, agree=int(ok and kl == r["k"]), secs=round(time.time() - t, 1), ilp_solves=B.ILP_STATS["solves"], ilp_disagree=B.ILP_STATS["disagree"])
    except Exception as e:
        return dict(file=f, hash="", n=-1, holes=-1, k_exact=-1, cov=-1, iters=-1, status="error:" + repr(e)[:120], k_label=-1, agree=0, secs=round(time.time() - t, 1), ilp_solves=-1, ilp_disagree=-1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["test"]); ap.add_argument("--procs", type=int, default=12); ap.add_argument("--time_limit", type=float, default=300); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tol", type=float, default=1e-12); ap.add_argument("--max_n", type=int, default=0); ap.add_argument("--max_iter", type=int, default=200); a = ap.parse_args()
    for split in a.splits:
        files = EXTRA.get(split) or sorted(glob.glob(str(DATASET_PATH / split / "*.pol")))
        if a.limit: files = files[:a.limit]
        if a.max_n: files = [f for f in files if read_pol(f).n_total <= a.max_n]
        t0 = time.time(); rows = []
        with Pool(a.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(one, [(f, split, a.time_limit, a.tol, a.max_iter) for f in files])):
                rows.append(r)
                if i % 200 == 0: print(f"[{split}] {i}/{len(files)} {time.time()-t0:.0f}s", flush=True)
        (CACHE / "eval").mkdir(exist_ok=True); out = CACHE / "eval" / f"optvg_{split}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["file"]))
        ok = [r for r in rows if r["status"] == "optimal"]; lab = [r for r in ok if r["k_label"] > 0]
        print(f"[{split}] done {len(rows)} in {time.time()-t0:.0f}s: optimal {len(ok)}, not converged {sum(r['status']=='notconverged' for r in rows)}, errors {sum(r['status'].startswith('error') for r in rows)}; "
              f"vs AGPIL label: equal {sum(r['agree'] for r in lab)}, exact<label {sum(r['k_exact']<r['k_label'] for r in lab)}, exact>label {sum(r['k_exact']>r['k_label'] for r in lab)} -> {out}", flush=True)
