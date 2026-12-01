"""Coupling diagnostic (cache witnesses, fast): policy proposal -> greedy completion to witness coverage 1.0 -> prune redundant
guards, vs greedy-from-scratch (+prune). Reports k/OPT_PG for each and the number of visibility evaluations the pipeline needs.
Usage: python scripts/coupling_diag.py --ckpt X [--split dev --limit 400 --stop_thr 0.05]. One JSON line."""
import sys, os, json, argparse, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="dev"); ap.add_argument("--limit", type=int, default=400)
ap.add_argument("--level", type=int, default=3); ap.add_argument("--stop_thr", type=float, default=0.05); a = ap.parse_args()
dev = os.environ.get("DEV", "cuda"); ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), ce=bool(ck.get("ce", False)), vertex_only=bool(ck.get("vertex_only", False))).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
ds = GraphDataset(a.split, level=a.level); rng = np.random.default_rng(0)
idx = [i for i in rng.permutation(len(ds)) if ds[i].opt_pg > 0 and not ds[i].name.startswith(("randvon", "vonkoch", "fat"))][:a.limit]
def prune(V, S):
    S = list(S); cov = V[S].any(0)
    for i in sorted(S, key=lambda r: V[r].sum()):
        rest = [r for r in S if r != i]
        if rest and (V[rest].any(0) == cov).all(): S = rest
    return S
def complete(V, S):
    S = list(S); covd = V[S].any(0) if S else np.zeros(V.shape[1], bool); add = 0
    while not covd.all():
        r = int(np.argmax((V & ~covd).sum(1))); S.append(r); covd |= V[r]; add += 1
    return S, add
rows = []
for s in range(0, len(idx), 50):
    gs = [ds[i] for i in idx[s:s + 50]]; b = to_dev(collate(gs), dev)
    with torch.no_grad(): t, p, _, k = pol.rollout(b, K=1, greedy=True, max_steps=int((0.45 if pol.ce else 0.34) * max(g.T for g in gs)) + 2, stop_thr=a.stop_thr if pol.ce else None)
    t = t.cpu().numpy(); p = p.cpu().numpy()
    for bi, g in enumerate(gs):
        V3 = g.vis(); P_ = V3.shape[1]; V = V3.reshape(-1, V3.shape[2]); m = t[bi] >= 0
        S = sorted(set((t[bi][m] * P_ + p[bi][m]).tolist())); cov0 = V[S].any(0).mean()
        Sp = prune(V, S); Sc, add = complete(V, S); Scp = prune(V, Sc); G, _ = complete(V, []); Gp = prune(V, G)
        rows.append((g.n, g.opt_pg, len(S), cov0, len(Sp), len(Sc), add, len(Scp), len(G), len(Gp)))
r = np.array(rows, float); o = r[:, 1]
out = dict(ckpt=a.ckpt, split=a.split, polygons=len(r), prop_k_over_opt=float(np.mean(r[:, 2] / o)), prop_cov=float(r[:, 3].mean()),
           prop_pruned_k_over_opt=float(np.mean(r[:, 4] / o)), completed_k_over_opt=float(np.mean(r[:, 5] / o)), completion_added_per_n=float(np.mean(r[:, 6] / r[:, 0])),
           completed_pruned_k_over_opt=float(np.mean(r[:, 7] / o)), greedy_k_over_opt=float(np.mean(r[:, 8] / o)), greedy_pruned_k_over_opt=float(np.mean(r[:, 9] / o)),
           frac_pipeline_le_greedy=float(np.mean(r[:, 7] <= r[:, 9])), frac_pipeline_lt_greedy=float(np.mean(r[:, 7] < r[:, 9])),
           frac_pipeline_le_opt=float(np.mean(r[:, 7] <= o)), vis_calls_per_n=float(np.mean((r[:, 5]) / r[:, 0])))
print(json.dumps(out))
