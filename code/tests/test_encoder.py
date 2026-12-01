import sys, os, torch, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.encoder import DualGraphEncoder, n_params
torch.manual_seed(0); ds = GraphDataset("dev"); b = collate([ds[i] for i in range(8)])
enc = DualGraphEncoder(); print("params", n_params(enc))
h, g = enc(b); assert h.shape == (b["x"].shape[0], enc.d) and g.shape == (8, enc.d) and torch.isfinite(h).all()
# permutation equivariance within a graph: permute nodes of graph 0, outputs must permute accordingly
G0 = ds[0]; T = G0.T; perm = torch.randperm(T); inv = torch.argsort(perm)
import copy; G1 = copy.deepcopy(G0); G1.x = G0.x[perm.numpy()]; G1.centroids = G0.centroids[perm.numpy()]; G1.tri_verts = G0.tri_verts[perm.numpy()]
G1.edge_index = inv.numpy()[G0.edge_index]
h0, _ = enc(collate([G0])); h1, _ = enc(collate([G1]))
assert torch.allclose(h1, h0[perm], atol=1e-4), "not permutation-equivariant"
# batching consistency: graph 0 alone vs inside the batch
assert torch.allclose(h[: T], h0, atol=1e-4), "batch changes outputs"
# GPU forward/backward timing on a 64-graph batch
dev = "cuda" if torch.cuda.is_available() else "cpu"; enc = enc.to(dev); bb = collate([ds[i] for i in range(64)]); bb = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in bb.items()}
import time; torch.cuda.synchronize() if dev == "cuda" else None; t = time.time()
for _ in range(5): h, g = enc(bb); (h.sum() + g.sum()).backward()
torch.cuda.synchronize() if dev == "cuda" else None; print(f"{dev}: fwd+bwd 64 graphs ({bb['x'].shape[0]} nodes) {(time.time()-t)/5*1000:.0f} ms")
print("encoder ok")
