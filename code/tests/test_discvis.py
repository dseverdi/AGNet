"""Disc-vis cache: (a) build/load round trip, (b) bias of witness coverage vs exact area coverage on greedy
sets, (c) ranking agreement of the first greedy pick (disc vs exact), (d) nearest-candidate scoring sanity."""
import sys, os, time, glob, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.config import DATASET_PATH
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.oracle.discvis import build, disc_coverage, greedy, cache_path

files = sorted(glob.glob(str(DATASET_PATH / "test" / "*.pol")))[::25][:14]   # Tvrdja (2731 candidates, ~30 s) is exercised by the batch builder instead
rng = np.random.default_rng(0); errs = []; agree = 0; t0 = time.time(); ncand = []
for f in files:
    P = read_pol(f); d = build(P, level=3, M=1000, seed=0, force=True); d2 = build(P, level=3, M=1000, seed=0)
    assert np.array_equal(d["vis"], d2["vis"]) and d["vis"].shape == (len(d["cand_xy"]), 1000), "round trip"
    ncand.append(len(d["cand_xy"]))
    O = VisibilityOracle(P); vis = d["vis"]
    # (b) greedy prefixes: disc coverage vs exact coverage
    ch = greedy(vis); 
    for k in sorted(set([1, max(1, len(ch) // 2), len(ch)])):
        errs.append(disc_coverage(vis, ch[:k]) - O.coverage(d["cand_xy"][ch[:k]]))
    assert O.coverage(d["cand_xy"][ch]) > 0.97, ("greedy on 1000 witnesses should nearly cover", f, O.coverage(d["cand_xy"][ch]))
    # (c) first pick: does the exact-area best candidate (among 40 random ones) match the disc best?
    sub = rng.choice(len(vis), size=min(40, len(vis)), replace=False)
    exact = np.array([O.visibility_polygon(*d["cand_xy"][i]).intersection(O.S).area / O.area for i in sub])
    disc = vis[sub].mean(axis=1)
    agree += int(np.corrcoef(exact, disc)[0, 1] > 0.95)
errs = np.array(errs)
print(f"{len(files)} polygons, candidates/polygon mean {np.mean(ncand):.0f} (max {max(ncand)}), build+check {time.time()-t0:.1f}s")
print(f"disc - exact coverage on greedy prefixes: mean {errs.mean():+.4f}  sd {errs.std():.4f}  max|.| {np.abs(errs).max():.4f}")
print(f"single-candidate area ranking: corr>0.95 on {agree}/{len(files)} polygons")
# greedy sets are selected ON the witnesses, so witness coverage is optimistically biased (~+0.8 pp mean, <=3.2 pp max observed on 25 polygons)
assert np.abs(errs).max() < 0.05 and 0 <= errs.mean() < 0.02, "witness coverage bias larger than expected"
assert agree >= len(files) - 1
print("discvis cache ok")

# regression: the AGPIL vertex optimum must cover every witness through the cache's VERTEX rows (1e-9 rounding bug)
from pgagp.geometry.polygon import read_solution_vertex
for f in sorted(glob.glob(str(DATASET_PATH / "test" / "randsimple-*.pol")))[:5]:
    P = read_pol(f); d = build(P, level=3, M=1000, seed=0, force=True); lab = P.all_points()[read_solution_vertex(f[:-4] + ".solution")]
    vrows = np.flatnonzero(d["cand_tri"] < 0); rows = [vrows[int(np.argmin(np.hypot(*(d["cand_xy"][vrows] - p).T)))] for p in lab]
    assert d["vis"][rows].any(axis=0).all(), ("vertex rows of cache do not cover all witnesses", f)
print("vertex-row regression ok")
