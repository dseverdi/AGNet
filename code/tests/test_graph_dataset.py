"""Graph dataset: build dev split, check shapes/invariants/candidate layout vs cache, collate a batch, timing."""
import sys, os, time, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.data.graph_dataset import GraphDataset, collate, build_graph
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.config import DATASET_PATH
t = time.time(); ds = GraphDataset("dev", rebuild=True); print(f"dev: {len(ds)} graphs built in {time.time()-t:.1f}s; T mean {np.mean(ds.lengths()):.0f} max {max(ds.lengths())}; labelled opt_pg {sum(g.opt_pg>0 for g in ds.graphs)} opt_vg {sum(g.opt_vg>0 for g in ds.graphs)}")
t = time.time(); ds2 = GraphDataset("dev"); print(f"reload from pickle {time.time()-t:.1f}s")
for g in ds.graphs[::200]:
    assert g.T == g.n + 2 * g.holes - 2 or g.holes > 0, (g.name, g.T, g.n)
    assert g.edge_index.max() < g.T and g.x.shape[1] == 10 and g.vis_packed.shape[0] >= g.T * g.G
    # candidate positions reconstructed from normalized tri_verts must be inside the polygon and see what the cache says
    P = read_pol(str(DATASET_PATH / "dev" / (g.name + ".pol"))); O = VisibilityOracle(P); xy = g.position_xy()[:, : g.G].reshape(-1, 2); vis = g.vis()[:, : g.G].reshape(-1, g.M)
    S = P.to_shapely(); import shapely; assert shapely.contains_xy(S, xy[:, 0], xy[:, 1]).all(), "candidate outside polygon"
    # spot-check 5 candidates: exact area of visibility polygon vs witness fraction
    for i in np.random.default_rng(0).choice(len(xy), 5, replace=False):
        a = O.visibility_polygon(*xy[i]).intersection(S).area / S.area; w = vis[i].mean(); assert abs(a - w) < 0.06, (g.name, i, a, w)
    assert abs(np.linalg.norm(g.tri_verts.reshape(-1, 2).max(0) - g.tri_verts.reshape(-1, 2).min(0)) - 1) < 1e-5, "normalization: bbox diagonal must be 1"
b = collate([ds[i] for i in range(16)]); print({k: tuple(v.shape) for k, v in b.items() if torch.is_tensor(v)})
assert b["edge_index"].max() < b["x"].shape[0] and b["ptr"][-1] == b["x"].shape[0] and (b["batch"][b["edge_index"][0]] == b["batch"][b["edge_index"][1]]).all()
print("graph dataset ok")

# corner rows: position_xy corners must equal the cache's vertex candidate coordinates, and vis() shape (T, P, M)
g = ds.graphs[3]; pxy = g.position_xy(); V = g.vis(); assert V.shape == (g.T, g.G + 3, g.M), V.shape
import numpy as np
z = np.load(__import__("pgagp.oracle.discvis", fromlist=["cache_path"]).cache_path(read_pol(str(DATASET_PATH / "dev" / (g.name + ".pol"))), 3, 1000, 0, True))
assert np.allclose(pxy[:, g.G:, :].reshape(-1, 2), z["cand_xy"][g.corner_rows.reshape(-1)], atol=1e-6), "corner rows mismatch"
print("corner rows ok")
