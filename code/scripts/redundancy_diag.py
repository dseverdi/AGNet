"""Redundancy diagnostic of a checkpoint on a split (cache-based, fast): prunable-guard fraction, low-gain fraction,
k/OPT_PG, cache coverage. Prints one JSON line. Usage: python scripts/redundancy_diag.py --ckpt X --split dev --limit 400 --level 3"""
import sys, os, json, argparse, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="dev"); ap.add_argument("--limit", type=int, default=400); ap.add_argument("--level", type=int, default=3); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
ds = GraphDataset(a.split, level=a.level); pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), use_dist=bool(ck.get("use_dist", True)), vertex_only=bool(ck.get("vertex_only", False))).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
rng = np.random.default_rng(0); idx = [i for i in rng.permutation(len(ds)) if ds[i].opt_pg > 0 and not ds[i].name.startswith(("randvon", "vonkoch", "fat"))][:a.limit]
rows = []
for s in range(0, len(idx), 50):
    gs = [ds[i] for i in idx[s:s+50]]; b = to_dev(collate(gs), dev)
    with torch.no_grad(): t, p, _, k = pol.rollout(b, K=1, greedy=True, max_steps=int(0.34 * max(g.T for g in gs)) + 2)
    t = t.cpu().numpy(); p = p.cpu().numpy()
    for bi, g in enumerate(gs):
        m = t[bi] >= 0; V = g.vis()[t[bi][m], p[bi][m]]; kk = V.shape[0]; cov = V.any(0).mean() if kk else 0.0
        keep = np.ones(kk, bool)
        for i in np.argsort(V.sum(1)):
            keep[i] = False
            if V[keep].any(0).mean() < cov - 1e-12: keep[i] = True
        covered = np.zeros(V.shape[1], bool); gains = []
        for i in range(kk): gains.append((V[i] & ~covered).mean()); covered |= V[i]
        rows.append((g.n, g.opt_pg, kk, keep.sum(), cov, np.mean(np.array(gains) < 0.005) if kk else 0))
r = np.array(rows)
out = dict(ckpt=a.ckpt, split=a.split, polygons=len(r), k_mean=float(r[:,2].mean()), k_over_opt=float(np.mean(r[:,2]/r[:,1])), k_pruned_over_opt=float(np.mean(r[:,3]/r[:,1])),
           redundant_frac=float(1 - r[:,3].sum()/r[:,2].sum()), low_gain_frac=float(r[:,5].mean()), cache_cov=float(r[:,4].mean()), frac_cov_ge_099=float((r[:,4] >= 0.99).mean()))
print(json.dumps(out))
