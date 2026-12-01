"""Arbitrate a suspected non-optimal AGSol label on one polygon.
(1) full-candidate iterative ILP at the default tolerance (1e-7) and at a tight tolerance (1e-12): k, uncovered area fraction;
(2) AGSol re-solve with the Gurobi back-end (fresh, label untouched).
  python scripts/check_label.py --pol <file.pol>"""
import sys, os, time, json, argparse, tempfile, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
from shapely.ops import unary_union
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.discvis import build
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.eval.baselines import ilp_cover_exact
from pgagp.data.agsol_driver import solve
ap = argparse.ArgumentParser(); ap.add_argument("--pol", required=True); ap.add_argument("--agsol_timeout", type=float, default=3000); ap.add_argument("--skip_ilp", action="store_true"); a = ap.parse_args()
P = read_pol(a.pol); O = VisibilityOracle(P); d = build(P, level=3, M=1000, seed=0); xy, vis = d["cand_xy"], d["vis"]; out = {}
def uncovered(G):
    vp = [O.visibility_polygon(x, y) for x, y in G]; U = unary_union([p for p in vp if p is not None]); D = O.S.difference(U)
    parts = list(getattr(D, "geoms", [D])) if not D.is_empty else []
    return float(D.area / O.area), len(parts), sorted((float(p.area / O.area) for p in parts), reverse=True)[:5]
for tol in ([] if a.skip_ilp else [1e-7, 1e-12]):
    t = time.time(); r = ilp_cover_exact(O, xy, vis, None, time_limit=600, max_iter=200, tol=tol); G = xy[np.asarray(r["chosen"])]
    fr, npart, top = uncovered(G); out[f"ilp_tol{tol:g}"] = dict(k=r["k"], iters=r["iters"], status=r["status"], cov=r["cov"], uncovered_frac=fr, n_uncovered_parts=npart, largest_parts=top, secs=round(time.time() - t, 1))
    np.save(f"/mnt/hdd/research/MLAG/pgagp/tmp/check_{Path(a.pol).stem}_tol{tol:g}.npy", G); print(f"ilp tol {tol:g}", json.dumps(out[f"ilp_tol{tol:g}"]), flush=True)
td = Path(tempfile.mkdtemp(dir="/mnt/hdd/research/MLAG/pgagp/tmp", prefix="chk_")); r = solve(a.pol, timeout_s=a.agsol_timeout, keep_sol=td / "grb.sol", backend="gurobi", threads=4)
out["agsol_gurobi"] = dict(k=r["k"], status=r["status"], secs=round(r["secs"], 1))
if r["status"] == "ok": out["agsol_gurobi"]["uncovered_frac"] = uncovered(np.asarray(r["guards"], dtype=float))[0]
print("agsol gurobi", json.dumps(out["agsol_gurobi"]), flush=True)
json.dump(out, open(f"/mnt/hdd/research/MLAG/pgagp/eval/check_label_{Path(a.pol).stem}.json", "w"), indent=1)
