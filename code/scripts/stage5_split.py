"""Stage 5: separating placement from stopping. The geo-free policy gets exact visibility for ONE decision at inference, no training.
Per polygon and per guard sequence (policy with its stop masked, hop-FPS, random, witness-greedy on the full candidate set):
  own      : the policy's own stop (policy only)                       -> k, exact coverage
  rm       : own stop + reverse-delete of guards whose removal leaves exact coverage unchanged
  vs99     : visibility-informed stop at exact coverage >= 0.99 (greedy completion if the sequence ends short)
  vs99rm   : vs99 + reverse-delete
  vs100    : visibility-informed stop at exact coverage 1.0 (greedy completion if short)
  vs100rm  : vs100 + reverse-delete
Each guard's CGAL visibility polygon is computed once and reused. Output: $PGAGP_CACHE/eval/stage5_<tag>_<split>.csv.
  DEV=cpu python scripts/stage5_split.py --ckpt <best.pt> --split test --stride 5 [--core_only 1 --exclude_dups <hashes.txt>]"""
import sys, os, csv, time, argparse, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shapely
from shapely.ops import unary_union
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy, arch_kwargs
from pgagp.train.po_bt import vis_batch
def _vk(pol, gs):   # extra rollout kwargs for coverage-state (positive-control) policies
    if not getattr(pol, 'cov_state', False): return {}
    V, W = vis_batch(gs); return dict(vis=V, wmask=W, env_tau=2.0)
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.discvis import build, greedy, poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.eval.baselines import complete_exact
from geo_baselines import rows_of, fps, tri_area, CEN
CORE = {"rand", "random", "randsimple", "simple", "min"}; TOL = 1e-9

class Vis:
    """Memoised exact visibility polygons per candidate row."""
    def __init__(self, O, xy): self.O, self.xy, self.m = O, xy, {}
    def __call__(self, r):
        if r not in self.m:
            vp = self.O.visibility_polygon(*self.xy[r]); self.m[r] = vp if vp is not None else shapely.Polygon()
        return self.m[r]

def cov_of(vis, rows, O): return float(unary_union([vis(r) for r in rows]).intersection(O.S).area / O.area) if rows else 0.0

def reverse_delete(vis, rows, O):
    """Drop guards (latest first) whose removal leaves exact covered area unchanged (within TOL of the area)."""
    rows = list(rows); full = unary_union([vis(r) for r in rows]).area if rows else 0.0
    for r in reversed(list(rows)):
        others = [q for q in rows if q != r]
        if not others: continue
        if full - unary_union([vis(q) for q in others]).area <= TOL * O.area: rows = others
    return rows

def vis_stop(vis, seq, O, xy, V, target):
    """Walk the sequence; stop at the first prefix with exact coverage >= target (1.0 -> 1 - TOL). Complete greedily if short."""
    U = shapely.Polygon(); chosen = []; thr = target - TOL if target >= 1 else target
    for r in seq:
        chosen.append(r); U = U.union(vis(r))
        if U.area / O.area >= thr: return chosen, False
    if target >= 1: return complete_exact(O, xy, chosen, V, tol=TOL), True
    # target < 1 and sequence exhausted: fall back to greedy completion on exact check as well
    return complete_exact(O, xy, chosen, V, tol=1 - target), True

def pipeline(name, seq, vis, O, xy, V, out, own=None, targets=("vs99", "vs100"), own_rm=True):
    t = time.time(); k_seq = len(seq)
    if own is not None:
        out[f"{name}_own_k"] = len(own); out[f"{name}_own_cov"] = round(cov_of(vis, own, O), 6)
        if own_rm: rm = reverse_delete(vis, own, O); out[f"{name}_rm_k"] = len(rm); out[f"{name}_rm_cov"] = round(cov_of(vis, rm, O), 6); out[f"{name}_rm_secs"] = round(time.time() - t, 3)
    for tag, tgt in [x for x in (("vs99", 0.99), ("vs100", 1.0)) if x[0] in targets]:
        t1 = time.time(); ch, completed = vis_stop(vis, seq, O, xy, V, tgt); out[f"{name}_{tag}_k"] = len(ch); out[f"{name}_{tag}_cov"] = round(cov_of(vis, ch, O), 6); out[f"{name}_{tag}_completed"] = int(completed)
        out[f"{name}_{tag}_secs"] = round(time.time() - t1, 3)
        t2 = time.time(); rm = reverse_delete(vis, ch, O); out[f"{name}_{tag}rm_k"] = len(rm); out[f"{name}_{tag}rm_cov"] = round(cov_of(vis, rm, O), 6); out[f"{name}_{tag}rm_secs"] = round(time.time() - t2, 3)
    out[f"{name}_seq_len"] = k_seq

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--stride", type=int, default=5); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--core_only", type=int, default=1); ap.add_argument("--exclude_dups", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--controls", type=int, default=1); ap.add_argument("--files", default=""); ap.add_argument("--opt_pg", type=int, default=0)
    ap.add_argument("--targets", default="vs99,vs100"); ap.add_argument("--methods", default=""); ap.add_argument("--own_rm", type=int, default=1); ap.add_argument("--shard", default="0/1"); a = ap.parse_args()   # optional restrictions; the defaults keep the earlier behaviour
    dev = os.environ.get("DEV", "cpu"); ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    pol = PointGuardPolicy(P=ck["P"], **arch_kwargs(ck), use_hops=bool(ck.get("use_hops", False)), use_dist=bool(ck.get("use_dist", True)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False)), cov_scale=float(ck.get("cov_scale", 0.0)), vertex_only=bool(ck.get("vertex_only", False))).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
    excl = set(open(a.exclude_dups).read().split()) if a.exclude_dups else set()
    if a.files:   # explicit polygon files (e.g. a real map); --opt_pg supplies the reference optimum
        files = a.files.split(","); ds = GraphDataset(a.split, level=3, files=files); sel = list(range(len(ds)))
        for g_ in ds.graphs: g_.opt_pg = a.opt_pg or g_.opt_pg
        polpath = {os.path.basename(f)[:-4]: f for f in files}
    else:
        ds = GraphDataset(a.split, level=3); sel = sorted(range(len(ds)), key=lambda j: ds[j].name)[::a.stride]
        sel = [j for j in sel if ds[j].opt_pg > 0 and (not a.core_only or ds[j].name.split("-")[0] in CORE)]
        from build_discvis import EXTRA; polpath = {os.path.basename(f)[:-4]: f for f in EXTRA.get(a.split, [])}
    if a.limit: sel = sel[:a.limit]
    si, sk = map(int, a.shard.split("/")); sel = sel[si::sk]; TG = tuple(a.targets.split(","))
    MT = set(a.methods.split(",")) if a.methods else ({"policy", "hopfps", "random", "wgreedy"} if a.controls else {"policy"})
    rows = []; t0 = time.time()
    for ii, j in enumerate(sel):
        g = ds[j]; P = read_pol(polpath.get(g.name, str(DATASET_PATH / a.split / (g.name + ".pol")))); h = poly_hash(P)
        if h in excl: continue
        O = VisibilityOracle(P); d = build(P, level=3, M=1000, seed=0); xy = d["cand_xy"]; V = g.vis_all(); assert len(xy) == V.shape[0], (len(xy), V.shape)
        vis = Vis(O, xy); out = dict(name=g.name, hash=h, n=g.n, holes=g.holes, T=g.T, opt_pg=g.opt_pg, fam=g.name.split("-")[0]); b = to_dev(collate([g]), dev)
        t = time.time()
        with torch.no_grad():
            tn, pn, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=int(0.34 * g.T) + 2, **_vk(pol, [g])); own = rows_of(g, tn[0].cpu().numpy(), pn[0].cpu().numpy())
            tf, pf, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=g.T, no_eos=True, **_vk(pol, [g])); seq_pol = rows_of(g, tf[0].cpu().numpy(), pf[0].cpu().numpy())
        out["infer_secs"] = round(time.time() - t, 3)
        if "policy" in MT: pipeline("policy", seq_pol, vis, O, xy, V, out, own=own, targets=TG, own_rm=bool(a.own_rm))
        if MT - {"policy"}:
            area = tri_area(g.tri_verts); hop = g.hops.astype(float); hop[hop > 60000] = 1e4; cen_t = int(np.argmin(hop.max(1)))
            if "hopfps" in MT: pipeline("hopfps", [t_ * g.G + CEN for t_ in fps(hop, cen_t, area)], vis, O, xy, V, out, targets=TG)
            if "random" in MT: pipeline("random", [t_ * g.G + CEN for t_ in np.random.default_rng(0).permutation(g.T)], vis, O, xy, V, out, targets=TG)
            if "wgreedy" in MT: pipeline("wgreedy", greedy(V, target=1.0), vis, O, xy, V, out, targets=TG)      # witness-greedy on the full candidate set (full information)
        out["secs"] = round(time.time() - t, 1); rows.append(out)
        if ii % 25 == 0: print(f"{ii}/{len(sel)} {time.time()-t0:.0f}s", flush=True)
    keys = []; [keys.append(k) for r in rows for k in r if k not in keys]
    tag = a.tag or os.path.basename(os.path.dirname(a.ckpt)); p = CACHE / "eval" / f"stage5_{tag}_{a.split}.csv"
    with open(p, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("done", len(rows), "->", p, flush=True)
    for m in ["policy", "hopfps", "random", "wgreedy"]:
        if f"{m}_vs99rm_k" in rows[0]:
            print(m, {s: round(float(np.mean([r[f"{m}_{s}_k"] / r["opt_pg"] for r in rows if f"{m}_{s}_k" in r])), 3) for s in ["own", "rm", "vs99", "vs99rm", "vs100", "vs100rm"] if f"{m}_{s}_k" in rows[0]}, flush=True)
