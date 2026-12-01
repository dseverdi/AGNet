"""Label dataset splits with exact point-guard optima (AGSol) in parallel, with per-instance timeout.
  python scripts/label_agsol.py --splits test dev train --timeout 600 --procs 20
Writes $PGAGP_CACHE/agsol/<split>/<hash>.sol and manifest $PGAGP_CACHE/agsol/labels_<split>.csv
(file, hash, n, holes, k_pg, secs, status, cov). Re-runs skip instances that already have a .sol."""
import sys, os, glob, time, argparse, csv; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from pathlib import Path
from pgagp.config import DATASET_PATH, CACHE
from pgagp.geometry.polygon import read_pol, read_agsol_sol
from pgagp.oracle.discvis import poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.data.agsol_driver import solve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from build_discvis import EXTRA

def one(args):
    f, split, timeout, backend, threads = args; P = read_pol(f); h = poly_hash(P); out = CACHE / "agsol" / split / f"{h}.sol"
    if out.exists():
        G = read_agsol_sol(str(out)); return (f, h, P.n_total, len(P.holes), len(G), 0.0, "cached", round(VisibilityOracle(P).coverage(G), 6))
    r = solve(f, timeout_s=timeout, keep_sol=out, backend=backend, threads=threads)
    cov = round(VisibilityOracle(P).coverage(r["guards"]), 6) if r["status"] == "ok" else -1.0
    return (f, h, P.n_total, len(P.holes), r["k"], round(r["secs"], 2), r["status"], cov)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["test"]); ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--procs", type=int, default=20); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", default="glpk", choices=["glpk", "gurobi"]); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--max_n", type=int, default=0); ap.add_argument("--no_csv", action="store_true"); a = ap.parse_args()
    Path("/mnt/hdd/research/MLAG/pgagp/tmp").mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        files = EXTRA.get(split) or sorted(glob.glob(str(DATASET_PATH / split / "*.pol")))
        if a.limit: files = files[:a.limit]
        if a.max_n: files = [f for f in files if read_pol(f).n_total <= a.max_n]
        t0 = time.time(); rows = []
        with Pool(a.procs) as pool:
            for i, row in enumerate(pool.imap_unordered(one, [(f, split, a.timeout, a.backend, a.threads) for f in files], chunksize=1)):
                rows.append(row)
                if i % 200 == 0: print(f"[{split}] {i}/{len(files)} {time.time()-t0:.0f}s", flush=True)
        out = CACHE / "agsol" / f"labels_{split}.csv"
        if a.no_csv: out = CACHE / "agsol" / f"labels_{split}_partial.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["file", "hash", "n", "holes", "k_pg", "secs", "status", "cov"]); w.writerows(sorted(rows))
        st = {s: sum(1 for r in rows if r[6] == s) for s in ("ok", "cached", "timeout", "error")}
        bad_cov = sum(1 for r in rows if r[6] in ("ok", "cached") and r[7] < 1 - 1e-6)
        print(f"[{split}] done {len(files)} in {time.time()-t0:.0f}s  status {st}  coverage<1: {bad_cov} -> {out}", flush=True)
