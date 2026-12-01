"""Discretised-visibility cache over triangle candidates.

For a polygon: candidates = barycentric grid (level L) inside every triangle of the CDT (plus, optionally, the
polygon vertices for baselines); witnesses = M uniform interior points (fixed seed). vis[c, m] = candidate c sees
witness m, computed with the exact CGAL oracle once and stored as packed bits. Training rewards read this matrix;
a continuous position is scored by its nearest candidate of the same triangle.
"""
import hashlib, numpy as np
from pathlib import Path
from ..config import CACHE
from ..geometry.polygon import PolygonWithHoles
from ..geometry.triangulate import triangulate, candidates
from .visibility import VisibilityOracle, sample_witnesses

def poly_hash(poly: PolygonWithHoles) -> str:
    """Content hash (never trust file names across releases)."""
    h = hashlib.sha1()
    for r in poly.rings: h.update(np.ascontiguousarray(r.round(9)).tobytes()); h.update(b"|")
    return h.hexdigest()[:16]

def cache_path(poly: PolygonWithHoles, level: int, M: int, seed: int, with_vertices: bool) -> Path:
    d = CACHE / "discvis" / f"L{level}_M{M}_s{seed}{'_v' if with_vertices else ''}"; d.mkdir(parents=True, exist_ok=True)
    return d / f"{poly_hash(poly)}.npz"

def build(poly: PolygonWithHoles, level: int = 3, M: int = 1000, seed: int = 0, with_vertices: bool = True, force: bool = False) -> dict:
    """Build (or load) the cache for one polygon. Returns dict with
    cand_xy (C,2), cand_tri (C,) [-1 for vertex candidates], cand_bary (G,3), witnesses (M,2),
    vis (C,M) bool, area, n_tris."""
    p = cache_path(poly, level, M, seed, with_vertices)
    if p.exists() and not force:
        z = np.load(p); d = {k: z[k] for k in z.files}
        d["vis"] = np.unpackbits(d["vis_packed"], axis=1, count=int(d["M"]))[:, :].astype(bool); return d
    tg = triangulate(poly); cxy, ctri, cbary = candidates(tg, level)
    if with_vertices:
        V = tg.points; cxy = np.vstack([cxy, V]); ctri = np.concatenate([ctri, -np.ones(len(V), dtype=ctri.dtype)])
    W = sample_witnesses(poly, M, seed); O = VisibilityOracle(poly)
    vis = np.stack([O.sees(x, y, W) for x, y in cxy]).astype(bool)
    d = dict(cand_xy=cxy.astype(np.float64), cand_tri=ctri.astype(np.int32), cand_bary=cbary.astype(np.float64),
             witnesses=W.astype(np.float64), vis_packed=np.packbits(vis, axis=1), M=np.int32(M), level=np.int32(level),
             area=np.float64(O.area), n_tris=np.int32(len(tg.tris)))
    np.savez_compressed(p, **d); d["vis"] = vis; return d

def disc_coverage(vis: np.ndarray, chosen) -> float:
    """Fraction of witnesses seen by the union of chosen candidate rows."""
    if len(chosen) == 0: return 0.0
    return float(vis[np.asarray(chosen)].any(axis=0).mean())

def greedy(vis: np.ndarray, target: float = 1.0, max_k: int = 10_000) -> list:
    """Greedy set cover on the witness matrix; returns chosen candidate indices in order."""
    M = vis.shape[1]; covered = np.zeros(M, dtype=bool); chosen = []
    while covered.mean() < target and len(chosen) < max_k:
        gain = (vis & ~covered).sum(axis=1); i = int(gain.argmax())
        if gain[i] == 0: break
        chosen.append(i); covered |= vis[i]
    return chosen
