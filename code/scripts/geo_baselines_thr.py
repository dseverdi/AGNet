"""Geometry-only baselines at equal information (no visibility at decision time), scored on the witness cache.
Each method yields an ordered guard sequence (cache rows). Metrics per polygon:
  cov_at_kpol : witness coverage after k_pol guards (k_pol = trained policy's native greedy guard count)
  k_at_tpol   : guards needed to reach the policy's own native coverage
  k_at_099 / k_at_100 : guards needed to reach witness coverage 0.99 / 1.0 (cap = full sequence length)
Methods: policy (trained, greedy, EOS masked to read the full sequence), untrained (same net, random init),
random (triangle order random, near-centroid lattice point; 5 seeds averaged), hopfps (farthest-point order in
dual-graph hops from the hop centre, near-centroid point), eucfps (same with centroid distance), reflex (reflex
vertices in hop-FPS order of their triangles, then hopfps triangles), fisk (smallest colour class of a 3-colouring
of the triangulation; simple polygons only; unordered, scored at its own size).
  DEV=cpu python scripts/geo_baselines.py --ckpt <best.pt> --split test --stride 5"""
import sys, os, json, argparse, csv, time, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import vis_batch
def _vk(pol, gs):   # extra rollout kwargs for coverage-state (positive-control) policies
    if not getattr(pol, 'cov_state', False): return {}
    V, W = vis_batch(gs); return dict(vis=V, wmask=W, env_tau=2.0)
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol
from pgagp.geometry.triangulate import triangulate
CEN = 1   # lattice index nearest the centroid at L3 (bary 0.2,0.4,0.4)
def rows_of(g, t, p):
    G = g.G; return [int(t_ * G + p_) if p_ < G else int(g.corner_rows[t_, p_ - G]) for t_, p_ in zip(t, p) if t_ >= 0]
def prefix_metrics(V, seq, k_pol, t_pol):
    covd = np.zeros(V.shape[1], bool); cov = []
    for r in seq: covd |= V[r]; cov.append(covd.mean())
    cov = np.array(cov) if cov else np.zeros(1); L = len(cov)
    first = lambda thr: int(np.argmax(cov >= thr - 1e-12)) + 1 if (cov >= thr - 1e-12).any() else L
    return dict(cov_at_kpol=float(cov[min(k_pol, L) - 1]), k_at_tpol=first(t_pol), k_at_090=first(0.90), k_at_095=first(0.95), k_at_098=first(0.98), k_at_099=first(0.99), k_at_0995=first(0.995), k_at_100=first(1.0), reached100=bool((cov >= 1 - 1e-12).any()))
def fps(D, start, order_tiebreak):
    T = D.shape[0]; chosen = [start]; mind = D[start].astype(float).copy()
    while len(chosen) < T:
        cand = np.where(np.isin(np.arange(T), chosen), -1, mind); best = cand.max()
        ties = np.flatnonzero(cand == best); nxt = ties[np.argmax(order_tiebreak[ties])]; chosen.append(int(nxt)); mind = np.minimum(mind, D[nxt])
    return chosen
def tri_area(tv): a, b, c = tv[:, 0], tv[:, 1], tv[:, 2]; return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
def vertex_rows_xy(g):
    xy = g.position_xy(); m = {}
    for t in range(g.T):
        for j in range(3): m[int(g.corner_rows[t, j])] = xy[t, g.G + j]
    rows = np.array(sorted(m)); return rows, np.array([m[r] for r in rows])
def match_rows(pts, rows, rxy):
    if len(pts) == 0: return []
    d = ((pts[:, None, :] - rxy[None, :, :]) ** 2).sum(-1); return rows[d.argmin(1)].tolist()
def reflex_points(P):
    P = P.oriented(); out = []
    for ring in P.rings:
        n = len(ring)
        for i in range(n):
            a, b, c = ring[i - 1], ring[i], ring[(i + 1) % n]
            if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) < 0: out.append(b)
    return np.array(out)
def fisk(P):
    tg = triangulate(P); tris = tg.tris; col = -np.ones(len(tg.points), int); col[tris[0]] = [0, 1, 2]
    from collections import deque
    adj = {}
    for ti, tr in enumerate(tris):
        for e in [(tr[0], tr[1]), (tr[1], tr[2]), (tr[2], tr[0])]: adj.setdefault(tuple(sorted(e)), []).append(ti)
    seen = {0}; q = deque([0])
    while q:
        ti = q.popleft(); tr = tris[ti]
        for e in [(tr[0], tr[1]), (tr[1], tr[2]), (tr[2], tr[0])]:
            for tj in adj[tuple(sorted(e))]:
                if tj in seen: continue
                seen.add(tj); tr2 = tris[tj]; known = [v for v in tr2 if col[v] >= 0]; unk = [v for v in tr2 if col[v] < 0]
                if len(unk) == 1: col[unk[0]] = 3 - sum(col[v] for v in known)
                q.append(tj)
    ok = all(len(set(col[tr])) == 3 for tr in tris) and (col >= 0).all()
    if not ok: return None
    c = np.bincount(col, minlength=3).argmin(); return tg.points[col == c]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--stride", type=int, default=5); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    dev = os.environ.get("DEV", "cpu"); ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False)), cov_scale=float(ck.get("cov_scale", 0.0)), vertex_only=bool(ck.get("vertex_only", False))).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
    torch.manual_seed(1234); unt = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False))).to(dev).eval()
    ds = GraphDataset(a.split, level=3); sel = sorted(range(len(ds)), key=lambda j: ds[j].name)[::a.stride]; sel = [j for j in sel if ds[j].opt_pg > 0]
    if a.limit: sel = sel[:a.limit]
    rows = []; t0 = time.time()
    for ii, j in enumerate(sel):
        g = ds[j]; V = g.vis_all(); b = to_dev(collate([g]), dev); out = dict(name=g.name, n=g.n, holes=g.holes, T=g.T, opt_pg=g.opt_pg, fam=g.name.split("-")[0])
        with torch.no_grad():
            tn, pn, _, kn = pol.rollout(b, K=1, greedy=True, max_steps=int(0.34 * g.T) + 2, **_vk(pol, [g]))
            seq_nat = rows_of(g, tn[0].cpu().numpy(), pn[0].cpu().numpy()); k_pol = len(seq_nat)
            tf, pf, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=g.T, no_eos=True, **_vk(pol, [g])); seq_pol = rows_of(g, tf[0].cpu().numpy(), pf[0].cpu().numpy())
            tu, pu, _, _ = unt.rollout(b, K=1, greedy=True, max_steps=g.T, no_eos=True); seq_unt = rows_of(g, tu[0].cpu().numpy(), pu[0].cpu().numpy())
        t_pol = float(V[seq_nat].any(0).mean()); out.update(k_pol=k_pol, cov_pol=t_pol)
        seqs = {"policy": seq_pol, "untrained": seq_unt}
        area = tri_area(g.tri_verts); hop = g.hops.astype(float); hop[hop > 60000] = 1e4
        cen_t = int(np.argmin(hop.max(1))); seqs["hopfps"] = [t * g.G + CEN for t in fps(hop, cen_t, area)]
        D = np.linalg.norm(g.centroids[:, None, :] - g.centroids[None, :, :], axis=-1); seqs["eucfps"] = [t * g.G + CEN for t in fps(D, int(np.argmin(D.max(1))), area)]
        P = read_pol(str(DATASET_PATH / a.split / (g.name + ".pol"))); vr, vxy = vertex_rows_xy(g)
        rx = match_rows(reflex_points(P), vr, vxy)
        tri_of_row = {int(g.corner_rows[t, k]): t for t in range(g.T) for k in range(3)}
        order_t = {t: i for i, t in enumerate(fps(hop, cen_t, area))}
        rx = sorted(set(rx), key=lambda r: order_t[tri_of_row[r]]); seqs["reflex"] = rx + [r for r in seqs["hopfps"] if r not in rx]
        for name, s in seqs.items():
            for k_, v in prefix_metrics(V, s, k_pol, t_pol).items(): out[f"{name}_{k_}"] = v
        rr = [prefix_metrics(V, [t * g.G + CEN for t in np.random.default_rng(s).permutation(g.T)], k_pol, t_pol) for s in range(5)]
        for k_ in rr[0]: out[f"random_{k_}"] = float(np.mean([x[k_] for x in rr]))
        fp = fisk(P) if g.holes == 0 else None
        if fp is not None:
            fr = sorted(set(match_rows(fp, vr, vxy))); out["fisk_k"] = len(fr); out["fisk_cov"] = float(V[fr].any(0).mean())
        rows.append(out)
        if ii % 50 == 0: print(f"{ii}/{len(sel)} {time.time()-t0:.0f}s", flush=True)
    keys = []; [keys.append(k) for r in rows for k in r if k not in keys]
    tag = os.path.basename(os.path.dirname(a.ckpt)); p = CACHE / "eval" / f"geo_baselines_{tag}_{a.split}_thr.csv"
    with open(p, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("done", len(rows), "->", p)
