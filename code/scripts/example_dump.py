"""Dump geometry for illustration figures: polygon, triangulation, candidates, hops, policy sequence with exact prefix
coverage, oracle cuts, reverse-delete sets, uncovered region at the 99% cut, AGSol optimum, random and greedy controls.
  python scripts/example_dump.py --ckpt ... --split test --name rand-88-68 --out /tmp/ex.json [--file path.pol --sol path.sol]"""
import sys, os, json, argparse, numpy as np, torch, shapely; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shapely.ops import unary_union
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol, read_agsol_sol
from pgagp.geometry.triangulate import triangulate
from pgagp.oracle.discvis import build, greedy, poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from stage5_split import Vis, cov_of, reverse_delete, vis_stop, _vk
from geo_baselines import rows_of, fps, tri_area, CEN

def geom(g): return shapely.geometry.mapping(g) if g is not None and not g.is_empty else None
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--file", default=""); ap.add_argument("--sol", default=""); ap.add_argument("--controls", type=int, default=1); a = ap.parse_args()
dev = "cpu"; ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False))).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
if a.file: ds = GraphDataset(a.split, level=3, files=[a.file]); g = ds[0]; P = read_pol(a.file)
else:
    ds = GraphDataset(a.split, level=3); j = [i for i in range(len(ds)) if ds[i].name == a.name][0]; g = ds[j]; P = read_pol(str(DATASET_PATH / a.split / (a.name + ".pol")))
h = poly_hash(P); O = VisibilityOracle(P); d = build(P, level=3, M=1000, seed=0); xy = d["cand_xy"]; V = g.vis_all(); vis = Vis(O, xy); tg = triangulate(P)
b = to_dev(collate([g]), dev)
with torch.no_grad():
    tn, pn, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=int(0.34 * g.T) + 2, **_vk(pol, [g])); own = rows_of(g, tn[0].cpu().numpy(), pn[0].cpu().numpy())
    tf, pf, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=g.T, no_eos=True, **_vk(pol, [g])); seq = rows_of(g, tf[0].cpu().numpy(), pf[0].cpu().numpy())
pref = []; U = shapely.Polygon()
for r in seq: U = U.union(vis(r)); pref.append(U.intersection(O.S).area / O.area)
c99, _ = vis_stop(vis, seq, O, xy, V, 0.99); c100, comp100 = vis_stop(vis, seq, O, xy, V, 1.0)
rm_own = reverse_delete(vis, own, O); rm99 = reverse_delete(vis, c99, O); rm100 = reverse_delete(vis, c100, O)
U99 = unary_union([vis(r) for r in c99]).intersection(O.S); R99 = O.S.difference(U99)
out = dict(name=a.name, hash=h, n=g.n, holes=g.holes, T=g.T, opt_pg=int(g.opt_pg), outer=P.outer.tolist(), holes_rings=[hh.tolist() for hh in P.holes],
           tri_points=tg.points.tolist(), tris=tg.tris.tolist(), dual_edges=tg.dual_edges.tolist(), centroids=tg.centroids.tolist(), cand_xy=xy.tolist(), G=int(g.G), P=int(g.P),
           hops_from_first=g.hops[int(tf[0][0])].astype(int).tolist(), seq_tris=[int(t_) for t_ in tf[0].cpu().numpy() if t_ >= 0],
           seq_xy=xy[seq].tolist(), seq_rows=[int(r) for r in seq], prefix_cov=[float(v) for v in pref], own_k=len(own), own_cov=float(cov_of(vis, own, O)), own_rows=[int(r) for r in own],
           rm_own_rows=[int(r) for r in rm_own], cut99_k=len(c99), cut99_rows=[int(r) for r in c99], rm99_rows=[int(r) for r in rm99], cut100_k=len(c100), cut100_completed=bool(comp100), rm100_rows=[int(r) for r in rm100],
           cov99=float(U99.area / O.area), uncovered99=geom(R99), area=float(O.area))
solp = a.sol or str(CACHE / "agsol" / a.split / f"{h}.sol")
if os.path.exists(solp): out["opt_xy"] = read_agsol_sol(solp).tolist(); out["opt_cov"] = float(O.coverage(np.array(out["opt_xy"])))
if a.controls:
    area = tri_area(g.tri_verts); hop = g.hops.astype(float); hop[hop > 60000] = 1e4; cen_t = int(np.argmin(hop.max(1)))
    for nm, sq in [("hopfps", [t_ * g.G + CEN for t_ in fps(hop, cen_t, area)]), ("random", [t_ * g.G + CEN for t_ in np.random.default_rng(0).permutation(g.T)]), ("wgreedy", greedy(V, target=1.0))]:
        ch, _ = vis_stop(vis, sq, O, xy, V, 0.99); rm = reverse_delete(vis, ch, O); out[f"{nm}_rm99_rows"] = [int(r) for r in rm]; out[f"{nm}_rm99_xy"] = xy[rm].tolist()
json.dump(out, open(a.out, "w")); print("done", a.name, "own", out["own_k"], round(out["own_cov"], 4), "cut99", out["cut99_k"], "rm99", len(rm99), "cut100", out["cut100_k"], "rm100", len(rm100), "opt", out.get("opt_xy") and len(out["opt_xy"]))
