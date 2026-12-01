import sys, os, glob, random, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from pgagp.config import DATASET_PATH
from pgagp.geometry.polygon import read_pol, write_pol, _signed_area, PolygonWithHoles

random.seed(0)
files = []
for split in ["test", "dev", "large"]:
    fs = sorted(glob.glob(str(DATASET_PATH / split / "*.pol"))); files += random.sample(fs, min(40, len(fs)))
holes_dirs = ["/mnt/hdd/projekti/archive/AGSol/final/instances/gB-simple-simple",
              "/mnt/hdd/projekti/archive/AGSol/final/instances/gD-ortho-ortho",
              "/mnt/hdd/research/MLAG/osijek/agp2013/gD-simple-simple"]
for d in holes_dirs:
    fs = sorted(glob.glob(d + "/*.pol")); files += random.sample(fs, min(20, len(fs)))
files += glob.glob("/mnt/hdd/research/MLAG/osijek/tvrdja/tvrdja_*.pol")
n_simple = n_holes = 0
for f in files:
    P = read_pol(f)
    # orientation
    assert _signed_area(P.outer) > 0, f
    assert all(_signed_area(h) < 0 for h in P.holes), f
    # counts match the header tokens
    tok = open(f).read().split(); assert P.n_outer == int(tok[0]), f
    if P.holes: assert len(P.holes) == int(tok[1 + 2 * P.n_outer]), f
    # area positive, holes inside outer
    assert P.area() > 0, f
    S = P.to_shapely(); assert S.is_valid and S.geom_type == "Polygon", (f, S.geom_type)
    assert abs(S.area - P.area()) / P.area() < 1e-9, f
    # round trip at the file's own resolution: re-read written file gives identical floats
    with tempfile.NamedTemporaryFile("w", suffix=".pol", delete=False) as t: tmp = t.name
    write_pol(P, tmp, denom=10**6); Q = read_pol(tmp)
    assert Q.n_total == P.n_total and np.allclose(Q.all_points(), P.all_points(), atol=1e-6), f
    os.unlink(tmp)
    # normalization
    N = P.normalized(); pts = N.all_points(); assert pts.min() >= -1e-12 and pts.max() <= 1 + 1e-12
    n_holes += bool(P.holes); n_simple += not P.holes
print(f"polygon I/O ok on {len(files)} files ({n_simple} simple, {n_holes} with holes)")

