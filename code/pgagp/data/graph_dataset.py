"""Graph dataset for the point-guard policy: one CDT dual graph per polygon + the disc-vis reward cache.

Per polygon (PolygonGraph): node features (T, F) rigid-motion invariant (TriGraph.feats), bidirectional edge_index
(2, 2E) over shared diagonals, normalized triangle vertices (T, 3, 2) and centroids (T, 2) (bbox-centred, divided by
the bbox diagonal), the barycentric grid (G, 3), and the packed visibility matrix vis (T*G + V, M) whose first T*G rows
follow the candidate layout index = t*G + g (vertex candidates come after and are ignored by the policy).
Labels: opt_pg (AGSol) and opt_vg (AGPIL .solution) when available.
"""
import os, glob, pickle, time, numpy as np, torch
from dataclasses import dataclass
from pathlib import Path
from ..config import DATASET_PATH, CACHE
from ..geometry.polygon import read_pol, read_solution_vertex, read_agsol_sol
from ..geometry.triangulate import triangulate, candidates, FEATURE_NAMES
from ..oracle.discvis import build, poly_hash

@dataclass
class PolygonGraph:
    name: str; hash: str; n: int; holes: int
    x: np.ndarray            # (T, F) float32
    edge_index: np.ndarray   # (2, 2E) int64
    tri_verts: np.ndarray    # (T, 3, 2) float64, normalized (float64 so that de-normalized corners hit the vertices exactly)
    centroids: np.ndarray    # (T, 2) float32, normalized
    bary: np.ndarray         # (G, 3) float32
    vis_packed: np.ndarray   # (T*G + V, ceil(M/8)) uint8
    corner_rows: np.ndarray  # (T, 3) int64: cache row of each triangle corner (vertex candidate), for 'corner' positions
    M: int; area: float; scale: float; offset: np.ndarray   # de-normalization: xy = norm * scale + offset
    opt_pg: int = -1; opt_vg: int = -1
    hops: np.ndarray = None          # (T, T) uint16 dual-graph hop distance (geometry-only proxy for visibility reach)
    opt_targets: np.ndarray = None   # (m, 3) int64 rows (guard_id, triangle, position): each AGSol optimal guard mapped to its incident triangle(s) and nearest candidate position
    @property
    def T(self): return self.x.shape[0]
    @property
    def G(self): return self.bary.shape[0]
    @property
    def P(self): return self.G + 3                       # positions per triangle: G lattice points + 3 corners
    def vis_all(self) -> np.ndarray:
        """(T*G + V, M) bool: all cache rows."""
        return np.unpackbits(self.vis_packed, axis=1, count=self.M).astype(bool)
    def vis(self) -> np.ndarray:
        """(T, P, M) bool visibility of every (triangle, position): lattice rows then the 3 corner rows."""
        A = self.vis_all(); return np.concatenate([A[: self.T * self.G].reshape(self.T, self.G, self.M), A[self.corner_rows]], axis=1)
    def position_xy(self) -> np.ndarray:
        """(T, P, 2) original-coordinate positions (lattice points then corners)."""
        tv = self.tri_verts.astype(np.float64) * self.scale + self.offset
        return np.concatenate([np.einsum("gk,tkd->tgd", self.bary.astype(np.float64), tv), tv], axis=1)

def build_graph(pol_path: str, level: int = 3, M: int = 1000, seed: int = 0, split: str = None) -> PolygonGraph:
    P = read_pol(pol_path); h = poly_hash(P); tg = triangulate(P)
    d = build(P, level=level, M=M, seed=seed)                   # loads the cache (builds on miss)
    assert int(d["n_tris"]) == len(tg.tris) and d["cand_tri"][: len(tg.tris) * len(d["cand_bary"])].reshape(len(tg.tris), -1)[:, 0].tolist() == list(range(len(tg.tris))), "cache/triangulation mismatch"
    mn, mx = P.bbox(); offset = (mn + mx) / 2; scale = float(np.linalg.norm(mx - mn))
    tv = ((tg.points[tg.tris] - offset) / scale).astype(np.float64)
    E = tg.dual_edges; ei = np.concatenate([E, E[:, ::-1]], axis=0).T.astype(np.int64) if len(E) else np.zeros((2, 0), np.int64)
    # corner rows: vertex candidates are cache rows T*G.. in tg.points order; match by coordinates
    V = d["cand_xy"][len(tg.tris) * len(d["cand_bary"]):]; T = len(tg.tris)
    key = {(round(float(x), 9), round(float(y), 9)): i for i, (x, y) in enumerate(V)}
    corner_rows = np.array([[T * len(d["cand_bary"]) + key[(round(float(x), 9), round(float(y), 9))] for x, y in tg.points[tri]] for tri in tg.tris], dtype=np.int64)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path
    T_ = len(tg.tris)
    if len(E):
        A_ = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(T_, T_)); hops = shortest_path(A_, directed=False, unweighted=True)
        hops[~np.isfinite(hops)] = 65000
    else: hops = np.zeros((T_, T_))
    hops = hops.astype(np.uint16)
    opt_pg = -1; opt_targets = None
    if split:
        sol = CACHE / "agsol" / split / f"{h}.sol"
        if sol.exists():
            Gs = read_agsol_sol(str(sol)); opt_pg = len(Gs)
            bary = d["cand_bary"].astype(np.float64); TVf = tg.points[tg.tris]
            pos_xy = np.concatenate([np.einsum("gk,tkd->tgd", bary, TVf), TVf], axis=1)   # (T, G+3, 2)
            A_, B_, C_ = TVf[:, 0], TVf[:, 1], TVf[:, 2]; det = (B_[:, 0] - A_[:, 0]) * (C_[:, 1] - A_[:, 1]) - (C_[:, 0] - A_[:, 0]) * (B_[:, 1] - A_[:, 1])
            tg_ = []
            for gi, q in enumerate(Gs):
                l1 = ((B_[:, 0] - q[0]) * (C_[:, 1] - q[1]) - (C_[:, 0] - q[0]) * (B_[:, 1] - q[1])) / det
                l2 = ((C_[:, 0] - q[0]) * (A_[:, 1] - q[1]) - (A_[:, 0] - q[0]) * (C_[:, 1] - q[1])) / det
                l3 = 1 - l1 - l2; inside = np.minimum(np.minimum(l1, l2), l3) >= -1e-9
                cands = np.flatnonzero(inside)
                if len(cands) == 0: cands = np.array([int(np.argmin(np.hypot(*(tg.centroids - q).T)))])
                for t in cands:   # a guard on a shared edge/vertex belongs to every incident triangle
                    pidx = int(np.argmin(np.hypot(*(pos_xy[t] - q).T))); tg_.append((gi, int(t), pidx))
            opt_targets = np.array(sorted(set(tg_)), dtype=np.int64).reshape(-1, 3)
    vs = pol_path[:-4] + ".solution"; opt_vg = len(read_solution_vertex(vs)) if os.path.exists(vs) else -1
    return PolygonGraph(name=os.path.basename(pol_path)[:-4], hash=h, n=P.n_total, holes=len(P.holes), x=tg.feats.astype(np.float32), edge_index=ei,
                        tri_verts=tv, centroids=((tg.centroids - offset) / scale).astype(np.float32), bary=d["cand_bary"].astype(np.float32),
                        vis_packed=d["vis_packed"], corner_rows=corner_rows, M=int(d["M"]), area=float(d["area"]), scale=scale, offset=offset.astype(np.float64), opt_pg=opt_pg, opt_vg=opt_vg, opt_targets=opt_targets, hops=hops)

class GraphDataset(torch.utils.data.Dataset):
    """All graphs of a split preloaded in RAM (packed vis); pickled once to $PGAGP_CACHE/graphs/<split>_L<level>.pkl."""
    def __init__(self, split: str, level: int = 3, M: int = 1000, seed: int = 0, limit: int = 0, files: list = None, rebuild: bool = False):
        self.split, self.level = split, level
        pk = CACHE / "graphs" / f"{split}_L{level}_M{M}_s{seed}.pkl"; pk.parent.mkdir(parents=True, exist_ok=True)
        if pk.exists() and not rebuild and files is None:
            self.graphs = pickle.load(open(pk, "rb"))
        else:
            files = files or sorted(glob.glob(str(DATASET_PATH / split / "*.pol")))
            self.graphs = []
            for f in files:
                try: self.graphs.append(build_graph(f, level, M, seed, split))
                except Exception as e: print(f"[GraphDataset] skip {f}: {e!r}")
            if limit == 0 and files is None or True: pickle.dump(self.graphs, open(pk, "wb"), protocol=4)
        if limit: self.graphs = self.graphs[:limit]
    def __len__(self): return len(self.graphs)
    def __getitem__(self, i): return self.graphs[i]
    def lengths(self): return [g.T for g in self.graphs]

def collate(graphs: list) -> dict:
    """Disjoint-union batch: x (N,F), edge_index (2,E) with offsets, batch (N,), ptr (B+1,), tri_verts (N,3,2), centroids (N,2),
    plus the graphs themselves (for the reward)."""
    xs, eis, bs, tvs, cs = [], [], [], [], []; off = 0; ptr = [0]
    Tm = max(g.T for g in graphs); H = torch.full((len(graphs), Tm, Tm), 1.0)
    CV = torch.zeros((len(graphs), Tm, 3), dtype=torch.long)   # vertex id of each triangle corner (vertex-only arm: global vertex occupancy)
    for b_, g in enumerate(graphs): CV[b_, :g.T] = torch.from_numpy(g.corner_rows - g.T * g.G)
    for b_, g in enumerate(graphs):
        if g.hops is not None: h_ = g.hops.astype(np.float32); d_ = max(1.0, float(h_[h_ < 60000].max())); H[b_, :g.T, :g.T] = torch.from_numpy(np.minimum(h_ / d_, 1.0))
    for b, g in enumerate(graphs):
        xs.append(torch.from_numpy(g.x)); eis.append(torch.from_numpy(g.edge_index) + off); bs.append(torch.full((g.T,), b, dtype=torch.long))
        tvs.append(torch.from_numpy(g.tri_verts.astype(np.float32))); cs.append(torch.from_numpy(g.centroids)); off += g.T; ptr.append(off)
    return dict(x=torch.cat(xs), edge_index=torch.cat(eis, dim=1), batch=torch.cat(bs), ptr=torch.tensor(ptr), tri_verts=torch.cat(tvs),
                centroids=torch.cat(cs), n_nodes=torch.tensor([g.T for g in graphs]), hops=H, corner_vid=CV, G=graphs[0].G, bary=torch.from_numpy(graphs[0].bary), graphs=graphs)
