"""Stage 4: Tvrda (s4) - main policy zero-shot, exact ILP on policy proposals (+vertices), vertex ILP, AGSol optimum.
Writes $PGAGP_CACHE/eval/tvrdja_stage4_tol12.json (rings, guards per method, uncovered pieces, metrics)."""
import sys, os, json, time, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shapely.ops import unary_union
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol, read_agsol_sol
from pgagp.oracle.discvis import build
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.eval.baselines import ilp_cover_exact
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from build_discvis import EXTRA
f = [p for p in EXTRA["tvrdja"] if p.endswith("tvrdja_s4.pol")][0]
ds = GraphDataset("tvrdja", level=3, files=[f]); g = ds[0]; P = read_pol(f); O = VisibilityOracle(P); d = build(P, level=3, M=1000, seed=0); xy, vis, ctri = d["cand_xy"], d["vis"], d["cand_tri"]
ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False); pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False))).cuda(); pol.load_state_dict(ck["model"]); pol.eval()
def rows_of(t, p):
    m = t >= 0; t, p = t[m], p[m]; G = g.G
    return sorted(set(np.where(p < G, t * G + p, g.corner_rows[t, np.clip(p - G, 0, 2)]).tolist()))
b = to_dev(collate([g]), "cuda"); ms = int(0.34 * g.T) + 2 + g.holes // 3
t0 = time.time()
with torch.no_grad(): tg, pg, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=ms)
t_pol = time.time() - t0
with torch.no_grad(): ts, ps, _, _ = pol.rollout(b, K=16, greedy=False, max_steps=ms)
S = rows_of(tg[0].cpu().numpy(), pg[0].cpu().numpy()); samp = set(S)
for k in range(16): samp |= set(rows_of(ts[k].cpu().numpy(), ps[k].cpu().numpy()))
def uncovered(rows):
    U = unary_union([O.visibility_polygon(*xy[i]) for i in rows]).intersection(O.S); R = O.S.difference(U)
    return [list(map(list, gg.exterior.coords)) for gg in getattr(R, "geoms", [R]) if gg.area > 0]
out = dict(n=P.n_total, holes=len(P.holes), T=g.T, rings=[list(map(list, P.outer))] + [list(map(list, h)) for h in P.holes])
cov = O.coverage(xy[S]); out["policy"] = dict(k=len(S), cov=cov, secs=t_pol, guards=xy[S].tolist(), uncovered=uncovered(S))
verts = np.flatnonzero(ctri < 0); prop = sorted(samp | set(verts.tolist()))
t0 = time.time(); r = ilp_cover_exact(O, xy, vis, np.asarray(prop), time_limit=300, max_iter=80, tol=1e-12); out["ilp_prop"] = dict(k=r["k"], cov=r["cov"], secs=time.time() - t0, status=r["status"], ncand=len(prop), guards=xy[r["chosen"]].tolist())
t0 = time.time(); r = ilp_cover_exact(O, xy, vis, verts, time_limit=300, max_iter=80, tol=1e-12); out["ilp_vert"] = dict(k=r["k"], cov=r["cov"], secs=time.time() - t0, status=r["status"], guards=xy[r["chosen"]].tolist())
A = read_agsol_sol("/mnt/hdd/research/MLAG/osijek/tvrdja/agsol/tvrdja_s4.sol"); out["agsol"] = dict(k=len(A), cov=O.coverage(np.asarray(A)), guards=np.asarray(A).tolist())
out["n_cand"] = len(xy)
json.dump(out, open("/mnt/hdd/research/MLAG/pgagp/eval/tvrdja_stage4_tol12.json", "w"))
print({k: {kk: vv for kk, vv in v.items() if kk not in ("guards", "uncovered")} if isinstance(v, dict) else v for k, v in out.items() if k != "rings"})
