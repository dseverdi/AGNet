import sys, os, time, torch, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy, n_params
from pgagp.train.reward import batch_rewards, coverage_from_cache
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.geometry.polygon import read_pol
from pgagp.config import DATASET_PATH
torch.manual_seed(0); ds = GraphDataset("dev"); P = ds[0].P
pol = PointGuardPolicy(P=P); print("policy params", n_params(pol), "(encoder", n_params(pol.enc), ")")
b = collate([ds[i] for i in range(4)]); K = 3
tris, poss, logp, k = pol.rollout(b, K=K); assert tris.shape[0] == 4 * K and torch.isfinite(logp).all() and (k >= 1).all()
assert ((poss >= 0) == (tris >= 0)).all() and (poss.max() < P)
for r in range(4 * K):                                      # chosen triangles valid for their graph and distinct (mask_used)
    T = ds[r // K].T; t = tris[r][tris[r] >= 0]; assert (t < T).all() and len(set(t.tolist())) == len(t)
g1 = pol.rollout(b, K=1, greedy=True); g2 = pol.rollout(b, K=1, greedy=True); assert torch.equal(g1[0], g2[0]), "greedy not deterministic"
R, C = batch_rewards(b["graphs"], tris, poss, K); assert R.shape == (4, K) and (C <= 1).all()
# cache coverage vs exact oracle coverage on one rollout per graph
for bi, g in enumerate(b["graphs"]):
    t = tris[bi * K].cpu().numpy(); p = poss[bi * K].cpu().numpy(); m = t >= 0
    xy = g.position_xy()[t[m], p[m]]; O = VisibilityOracle(read_pol(str(DATASET_PATH / "dev" / (g.name + ".pol")))); ex = O.coverage(xy)
    assert abs(ex - C[bi, 0].item()) < 0.02, (g.name, ex, C[bi, 0].item())   # cache vs exact: sampling error only
# throughput: B=64, K=8 rollouts on GPU with max_steps = n/2
dev = "cuda" if torch.cuda.is_available() else "cpu"; pol = pol.to(dev); bb = collate([ds[i] for i in range(64)]); bb = {kk: (v.to(dev) if torch.is_tensor(v) else v) for kk, v in bb.items()}
torch.cuda.synchronize() if dev == "cuda" else None; t0 = time.time(); tris, poss, logp, k = pol.rollout(bb, K=8, max_steps=100); logp.sum().backward(); torch.cuda.synchronize() if dev == "cuda" else None
t1 = time.time(); R, C = batch_rewards(bb["graphs"], tris, poss, 8); t2 = time.time()
print(f"{dev}: rollout+backward B=64 K=8: {t1-t0:.2f}s; cache rewards {t2-t1:.2f}s; mean guards {k.float().mean():.1f} mean cov {C.mean():.3f}")
print("policy ok")
