"""Write agsol/labels_agp2013_gDsimple.csv from the stored .sol files (the labelling run was stopped before writing it).
Unsolved instances get k_pg -1, status 'unsolved'; solved ones are re-verified (coverage with the exact-visibility oracle)."""
import sys, os, csv; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from pgagp.config import CACHE
from pgagp.geometry.polygon import read_pol, read_agsol_sol
from pgagp.oracle.discvis import poly_hash
from pgagp.oracle.visibility import VisibilityOracle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from build_discvis import EXTRA
def one(f):
    P = read_pol(f); h = poly_hash(P); sol = CACHE / "agsol" / "agp2013_gDsimple" / f"{h}.sol"
    if not sol.exists(): return (f, h, P.n_total, len(P.holes), -1, "", "unsolved", -1.0)
    G = read_agsol_sol(str(sol)); return (f, h, P.n_total, len(P.holes), len(G), "", "cached", round(VisibilityOracle(P).coverage(G), 6))
if __name__ == "__main__":
    with Pool(8) as pool: rows = pool.map(one, EXTRA["agp2013_gDsimple"], chunksize=1)
    with open(CACHE / "agsol" / "labels_agp2013_gDsimple.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "hash", "n", "holes", "k_pg", "secs", "status", "cov"]); w.writerows(sorted(rows))
    print("solved", sum(r[4] > 0 for r in rows), "of", len(rows), "min cov", min(r[7] for r in rows if r[4] > 0))
