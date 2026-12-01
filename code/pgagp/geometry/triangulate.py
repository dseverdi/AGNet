"""Constrained Delaunay triangulation of a polygon with holes (no Steiner points), dual graph,
invariant triangle features and per-triangle barycentric candidate grids."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import triangle as _tr
from .polygon import PolygonWithHoles

@dataclass
class TriGraph:
    points: np.ndarray        # (V, 2) all polygon vertices (outer then holes), original coordinates
    tris: np.ndarray          # (T, 3) vertex indices, CCW
    dual_edges: np.ndarray    # (E, 2) pairs of triangle ids sharing a diagonal (each pair once)
    boundary_sides: np.ndarray  # (T, 3) ring id (0 outer, k hole) of side opposite corner j, or -1 if interior diagonal
    feats: np.ndarray         # (T, F) rigid-motion-invariant features (see FEATURE_NAMES)
    centroids: np.ndarray     # (T, 2)
    incenters: np.ndarray     # (T, 2)
    areas: np.ndarray         # (T,)
    scale: float              # polygon bbox diagonal, used to normalize lengths

FEATURE_NAMES = ["len_a", "len_b", "len_c", "ang_a", "ang_b", "ang_c", "area_frac",
                 "n_boundary_sides", "touches_outer", "touches_hole"]

def _hole_marker(h: np.ndarray) -> np.ndarray:
    from shapely.geometry import Polygon
    return np.asarray(Polygon(h).representative_point().coords[0])

def triangulate(poly: PolygonWithHoles) -> TriGraph:
    pts = poly.all_points(); ring = poly.ring_index()
    # merge coincident vertices (rings touching at a point) -> valid PSLG for Triangle
    uniq, inverse = np.unique(pts.round(9), axis=0, return_inverse=True); inverse = inverse.ravel()
    segs = []; off = 0
    for r in poly.rings:
        m = len(r); segs += [[inverse[off + i], inverse[off + (i + 1) % m]] for i in range(m)]; off += m
    segs = [s for s in segs if s[0] != s[1]]
    inp = {"vertices": uniq, "segments": np.asarray(segs, dtype=np.int32)}
    if poly.holes:
        inp["holes"] = np.vstack([_hole_marker(h) for h in poly.holes])
    out = _tr.triangulate(inp, "pQ")            # p = PSLG (constrained Delaunay), Q = quiet; no quality switch -> no Steiner points
    assert len(out["vertices"]) == len(uniq), "Steiner points were inserted"
    tris = out["triangles"].astype(np.int64)
    pts = uniq                                   # triangles index the merged vertex set
    # enforce CCW
    A, B, C = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    cross = (B[:, 0]-A[:, 0])*(C[:, 1]-A[:, 1]) - (B[:, 1]-A[:, 1])*(C[:, 0]-A[:, 0])
    flip = cross < 0; tris[flip] = tris[flip][:, [0, 2, 1]]
    A, B, C = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    areas = 0.5 * np.abs(cross)
    # sides: side j is opposite corner j -> (j+1, j+2)
    boundary_edges = {}
    off = 0
    for rid, r in enumerate(poly.rings):
        m = len(r)
        for i in range(m):
            a, b = inverse[off + i], inverse[off + (i + 1) % m]
            if a != b: boundary_edges[(min(a, b), max(a, b))] = rid
        off += m
    edge_owner = {}
    boundary_sides = -np.ones((len(tris), 3), dtype=np.int64)
    for t, (i0, i1, i2) in enumerate(tris):
        corners = (i0, i1, i2)
        for j in range(3):
            a, b = corners[(j + 1) % 3], corners[(j + 2) % 3]; key = (min(a, b), max(a, b))
            if key in boundary_edges: boundary_sides[t, j] = boundary_edges[key]
            else: edge_owner.setdefault(key, []).append(t)
    dual = np.array([v for v in edge_owner.values() if len(v) == 2], dtype=np.int64).reshape(-1, 2)
    # invariant features
    la = np.linalg.norm(C - B, axis=1); lb = np.linalg.norm(A - C, axis=1); lc = np.linalg.norm(B - A, axis=1)
    def ang(opp, s1, s2):
        return np.arccos(np.clip((s1**2 + s2**2 - opp**2) / (2 * s1 * s2), -1, 1))
    aa, ab = ang(la, lb, lc), ang(lb, la, lc); ac = np.pi - aa - ab
    mn, mx = poly.bbox(); scale = float(np.linalg.norm(mx - mn))
    nb = (boundary_sides >= 0).sum(1); touches_outer = (boundary_sides == 0).any(1); touches_hole = (boundary_sides > 0).any(1)
    feats = np.column_stack([la / scale, lb / scale, lc / scale, aa / np.pi, ab / np.pi, ac / np.pi,
                             areas / poly.area(), nb / 3.0, touches_outer, touches_hole]).astype(np.float32)
    centroids = (A + B + C) / 3.0
    incenters = (la[:, None] * A + lb[:, None] * B + lc[:, None] * C) / (la + lb + lc)[:, None]
    return TriGraph(pts, tris, dual, boundary_sides, feats, centroids, incenters, areas, scale)

def barycentric_grid(level: int) -> np.ndarray:
    """Strictly interior barycentric lattice: all positive integer triples summing to level+2, divided by level+2.
    level 1 -> 1 point (centroid), 2 -> 3, 3 -> 6, 4 -> 10."""
    s = level + 2
    return np.array([[i / s, j / s, (s - i - j) / s] for i in range(1, s) for j in range(1, s - i)], dtype=np.float64)

def candidates(tg: TriGraph, level: int) -> tuple:
    """Returns (cand_xy (T*G, 2), cand_tri (T*G,), cand_bary (G, 3)) for the barycentric grid of given level."""
    bary = barycentric_grid(level)
    A, B, C = tg.points[tg.tris[:, 0]], tg.points[tg.tris[:, 1]], tg.points[tg.tris[:, 2]]
    xy = (bary[None, :, 0:1] * A[:, None] + bary[None, :, 1:2] * B[:, None] + bary[None, :, 2:3] * C[:, None])  # (T, G, 2)
    T, G = xy.shape[:2]
    return xy.reshape(T * G, 2), np.repeat(np.arange(T), G), bary

def dual_components(tg: TriGraph) -> int:
    parent = list(range(len(tg.tris)))
    def f(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in tg.dual_edges: parent[f(a)] = f(b)
    return len({f(i) for i in range(len(tg.tris))})

