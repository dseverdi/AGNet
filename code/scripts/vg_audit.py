"""Audit exact-coverage slack of stored vertex-guard optima: uncovered area fraction (exact CGAL visibility polygons,
double-precision union) of $PGAGP_CACHE/optvg/<split>/<hash>.vsol for every polygon of the AGPIL splits.
  python scripts/vg_audit.py --procs 8   ->  $PGAGP_CACHE/eval/vg_audit.csv (split, file, hash, n, k, uncovered_frac, n_parts, largest_part)"""
import sys, os, csv, argparse, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from shapely.ops import unary_union
from pgagp.config import CACHE
from pgagp.geometry.polygon import read_pol, read_agsol_sol
from pgagp.oracle.visibility import VisibilityOracle
def one(args):
    s, f, h, kind = args
    try:
        P = read_pol(f); O = VisibilityOracle(P)
        if kind == "pg": G = np.asarray(read_agsol_sol(str(CACHE / "agsol" / s / f"{h}.sol")), dtype=float); L = [str(len(G))]
        else: L = open(CACHE / "optvg" / s / f"{h}.vsol").read().split(); G = P.all_points()[np.array(list(map(int, L[1:])), dtype=int)]
        vp = [O.visibility_polygon(x, y) for x, y in G]; D = O.S.difference(unary_union([p for p in vp if p is not None]))
        parts = [] if D.is_empty else [g.area / O.area for g in getattr(D, "geoms", [D])]
        return dict(split=s, file=f, hash=h, n=P.n_total, k=int(L[0]), uncovered_frac=float(sum(parts)), n_parts=len(parts), largest_part=float(max(parts, default=0.0)))
    except Exception as e:
        return dict(split=s, file=f, hash=h, n=-1, k=-1, uncovered_frac=-1.0, n_parts=-1, largest_part=-1.0)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--splits", nargs="+", default=["test", "dev", "large", "train"])
    ap.add_argument("--kind", default="vg", choices=["vg", "pg"]); ap.add_argument("--tag", default=""); a = ap.parse_args()
    if a.kind == "pg": jobs = [(s, r["file"], r["hash"], "pg") for s in a.splits for r in csv.DictReader(open(CACHE / "agsol" / f"labels_{s}.csv")) if r["status"] in ("ok", "cached")]
    else: jobs = [(s, r["file"], r["hash"], "vg") for s in a.splits for r in csv.DictReader(open(CACHE / "eval" / f"optvg_{s}.csv")) if r["status"] in ("optimal", "max_iter", "notconverged") and int(r["k_exact"]) > 0]
    with Pool(a.procs) as pool: rows = pool.map(one, jobs, chunksize=8)
    with open(CACHE / "eval" / f"{a.kind}_audit{a.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    u = np.array([r["uncovered_frac"] for r in rows])
    for t in [0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7]: print(f"uncovered > {t:g}: {(u > t).sum()}")
    print("errors", (u < 0).sum(), "of", len(u))
