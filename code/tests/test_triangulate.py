import sys, os, glob, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, shapely
from pgagp.config import DATASET_PATH
from pgagp.geometry.polygon import read_pol
from pgagp.geometry.triangulate import triangulate, candidates, dual_components, barycentric_grid

random.seed(1); files = []
for split in ["train", "test", "large"]:
    fs = sorted(glob.glob(str(DATASET_PATH / split / "*.pol"))); files += random.sample(fs, 40)
for d in ["/mnt/hdd/projekti/archive/AGSol/final/instances/gB-simple-simple", "/mnt/hdd/projekti/archive/AGSol/final/instances/gD-ortho-ortho"]:
    files += random.sample(sorted(glob.glob(d + "/*.pol")), 20)
files += ["/mnt/hdd/research/MLAG/osijek/tvrdja/tvrdja_s1.pol"]
assert len(barycentric_grid(1)) == 1 and len(barycentric_grid(2)) == 3 and len(barycentric_grid(3)) == 6 and len(barycentric_grid(4)) == 10
t0 = time.time(); worst = 0
for f in files:
    P = read_pol(f); S = P.to_shapely(); tg = triangulate(P)
    h = len(P.holes); n = P.n_total
    n_u = len(tg.points); pinched = n_u < n
    if not pinched: assert len(tg.tris) == n + 2 * h - 2, (f, len(tg.tris), n, h)   # Euler: no Steiner points
    rel = abs(tg.areas.sum() - P.area()) / P.area(); worst = max(worst, rel); assert rel < 1e-9, (f, rel)
    assert shapely.contains_xy(S, tg.centroids[:, 0], tg.centroids[:, 1]).all(), f
    assert dual_components(tg) == 1, (f, dual_components(tg))
    if not pinched:
        assert len(tg.dual_edges) == len(tg.tris) - 1 + h, f                  # dual of polygon with h holes has T-1+h diagonals
        assert (tg.boundary_sides >= 0).sum() == n, f                          # every boundary edge belongs to exactly one triangle
    for lvl in (1, 2, 3):
        xy, ctri, bary = candidates(tg, lvl)
        assert len(xy) == len(tg.tris) * len(bary)
        assert shapely.contains_xy(S, xy[:, 0], xy[:, 1]).all(), (f, lvl)       # strictly interior
    assert np.isfinite(tg.feats).all() and tg.feats[:, :3].max() <= 1.0 and abs(tg.feats[:, 3:6].sum(1) - 1).max() < 1e-6
print(f"triangulation ok on {len(files)} polygons; worst area rel err {worst:.1e}; {time.time()-t0:.1f}s")

