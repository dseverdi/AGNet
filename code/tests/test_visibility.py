import sys, os, glob, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from pgagp.config import DATASET_PATH
from pgagp.geometry.polygon import read_pol, read_solution_vertex, read_agsol_sol
from pgagp.oracle.visibility import VisibilityOracle, sample_witnesses

random.seed(2)
# (a) AGPIL vertex-guard optima -> coverage 1
fs = random.sample(sorted(glob.glob(str(DATASET_PATH / "test" / "*.pol"))), 60) + random.sample(sorted(glob.glob(str(DATASET_PATH / "train" / "*.pol"))), 40)
t0 = time.time(); covs = []
for f in fs:
    P = read_pol(f); sol = read_solution_vertex(f[:-4] + ".solution")
    if not sol: continue
    O = VisibilityOracle(P); covs.append(O.coverage(P.all_points()[sol]))
covs = np.array(covs); print(f"vertex optima: n={len(covs)} min cov {covs.min():.6f} mean {covs.mean():.6f}  ({time.time()-t0:.1f}s)")
assert covs.min() > 1 - 1e-6, covs.min()
# (b) AGSol point-guard solutions (vertex, on-edge and interior guards; Tvrdja s4 has holes AND pinch vertices) -> coverage 1
import glob
pairs = [("/mnt/hdd/research/MLAG/osijek/tvrdja/tvrdja_s4.pol", "/mnt/hdd/research/MLAG/osijek/tvrdja/agsol/tvrdja_s4.sol"),
         ("/mnt/hdd/projekti/archive/AGSol/final/instances/randsimple-20-1.pol", "/mnt/hdd/projekti/archive/AGSol/final/instances/randsimple-20-1.sol")]
pairs += [(f[:-4] + ".pol", f) for f in sorted(glob.glob("/mnt/hdd/research/MLAG/pgagp/agsol_check/*.sol"))]
for pol, sol in pairs:
    P = read_pol(pol); G = read_agsol_sol(sol); O = VisibilityOracle(P); cv = O.coverage(G)
    print(f"AGSol {os.path.basename(pol)}: {len(G)} guards cov {cv:.6f}"); assert cv > 1 - 1e-6, cv
# (c) a single guard never covers more than the polygon, witnesses agree with area on a star-like case
P = read_pol(fs[0]); O = VisibilityOracle(P); W = sample_witnesses(P, 2000, 0)
S = P.to_shapely(); import shapely; assert shapely.contains_xy(S, W[:, 0], W[:, 1]).all() and len(W) == 2000
g = P.all_points()[0]; vp = O.visibility_polygon(*g); frac_area = vp.intersection(S).area / S.area; frac_w = O.sees(*g, W).mean()
print(f"single guard: area frac {frac_area:.3f} witness frac {frac_w:.3f}"); assert abs(frac_area - frac_w) < 0.05
print("visibility oracle ok")

