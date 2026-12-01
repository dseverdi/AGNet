"""Coverage-proxy study: how well do geometry-only features predict 'triangle already covered' during rollouts of the
plain checkpoint? Features: Euclidean centroid distance to nearest guard; dual-graph hops to nearest guarded triangle;
guarded-triangle flag. Label: majority of the triangle's lattice positions' witnesses... simplified: a triangle is
'covered' if its centroid-lattice witnesses... we use the cache: fraction of the triangle's 6 lattice points whose
own witness-row is dominated -> instead label = whether the triangle's centroid IS SEEN by the placed guards, using the
symmetry trick: centroid seen by guard g iff g's row sees the centroid -> approximated by witness nearest to centroid."""
import sys, os, json, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
from sklearn.metrics import roc_auc_score
dev = "cuda"; ck = torch.load("/mnt/hdd/research/MLAG/pgagp/runs/full_L3_seed1234/best.pt", map_location=dev, weights_only=False)
ds = GraphDataset("dev"); pol = PointGuardPolicy(P=ck["P"]).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
rng = np.random.default_rng(1); idx = rng.permutation(len(ds))[:300]; X = {"dist": [], "hops": [], "guarded": []}; y = []
for s in range(0, len(idx), 50):
    gs = [ds[i] for i in idx[s:s+50]]; b = to_dev(collate(gs), dev)
    with torch.no_grad(): t, p, _, k = pol.rollout(b, K=1, greedy=True, max_steps=int(0.34 * max(g.T for g in gs)) + 2)
    t = t.cpu().numpy(); p = p.cpu().numpy()
    for bi, g in enumerate(gs):
        m = t[bi] >= 0; T_ = t[bi][m]; P_ = p[bi][m]; V = g.vis(); W = ds[0].__class__  # noqa
        from pgagp.oracle.discvis import cache_path
        # witnesses nearest to each centroid
        from pgagp.geometry.polygon import read_pol
        from pgagp.config import DATASET_PATH
        z = np.load(cache_path(read_pol(str(DATASET_PATH / "dev" / (g.name + ".pol"))), 3, 1000, 0, True)); Wit = z["witnesses"]
        cen = g.centroids * g.scale + g.offset; near = np.argmin(((cen[:, None, :] - Wit[None, :, :]) ** 2).sum(-1), axis=1)   # (T,)
        hops = g.hops.astype(float); hops[hops > 60000] = np.nan
        covered = np.zeros(g.M, bool)
        for step in range(len(T_)):
            if step > 0:   # state before placing guard `step`
                used = T_[:step]; d = np.min(np.linalg.norm(g.centroids[:, None, :] - g.centroids[used][None, :, :], axis=-1), axis=1)
                h = np.nanmin(hops[:, used], axis=1); lab = covered[near]
                X["dist"].append(-d); X["hops"].append(-h); X["guarded"].append(np.isin(np.arange(g.T), used).astype(float)); y.append(lab)
            covered |= V[T_[step], P_[step]]
y = np.concatenate(y); res = {k: float(roc_auc_score(y, np.concatenate(v))) for k, v in X.items()}; res["n_samples"] = int(len(y)); res["pos_rate"] = float(y.mean())
print(json.dumps(res))
