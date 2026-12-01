"""Exact visibility for polygons with holes via CGAL triangular-expansion visibility (skgeom).
Query points may be interior points or polygon vertices (vertices are nudged into the free space)."""
from __future__ import annotations
import math
import numpy as np
import skgeom as sg
import shapely
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely.prepared import prep
from ..geometry.polygon import PolygonWithHoles

class VisibilityOracle:
    def __init__(self, poly: PolygonWithHoles):
        self.poly = poly; self.S = poly.to_shapely(); self._prep = prep(self.S)
        self.arr = sg.arrangement.Arrangement()
        for ring in poly.rings:
            pts = [sg.Point2(float(x), float(y)) for x, y in ring]
            for j in range(len(pts)):
                a, b = pts[j], pts[(j + 1) % len(pts)]
                if a != b: self.arr.insert(sg.Segment2(a, b))
        self.tev = sg.TriangularExpansionVisibility(self.arr)
        mn, mx = poly.bbox(); self.scale = float(np.linalg.norm(mx - mn))
        # Halfedges bounding the FREE SPACE (the face to the left of the halfedge lies inside the polygon).
        # Note: hole interiors are bounded faces of the arrangement too, so 'bounded' alone is not enough.
        self._free_he = [he for he in self.arr.halfedges if self._is_free_he(he)]
        # exact queries AT polygon vertices: free-space halfedge whose target is the vertex
        self._vertex_he = {}
        for he in self._free_he:
            t = he.target().point(); key = (round(float(t.x()), 9), round(float(t.y()), 9))
            self._vertex_he.setdefault(key, []).append(he)   # >1 entry only at pinch vertices (two free sectors)
        self._key = lambda x, y: (round(float(x), 9), round(float(y), 9))
        from scipy.spatial import cKDTree
        self._verts = np.array([[float(he.target().point().x()), float(he.target().point().y())] for hes_ in self._vertex_he.values() for he in hes_[:1]])
        self._vtree = cKDTree(self._verts) if len(self._verts) else None
        self.area = float(self.S.area)

    def _is_free_he(self, he) -> bool:
        if he.face().is_unbounded(): return False
        a, b = he.source().point(), he.target().point()
        ax, ay, bx, by = float(a.x()), float(a.y()), float(b.x()), float(b.y())
        dx, dy = bx - ax, by - ay; L = (dx * dx + dy * dy) ** 0.5
        if L == 0: return False
        eps = 1e-7 * self.scale                      # probe slightly to the LEFT of the halfedge (its incident face)
        return self._prep.contains(Point((ax + bx) / 2 - dy / L * eps, (ay + by) / 2 + dx / L * eps))

    def _edge_halfedge(self, x: float, y: float):
        """Halfedge (with bounded face) whose segment contains (x, y), snapping the point onto it; None if not found."""
        q = Point(x, y); best = None
        for he in self._free_he:
            a, b = he.source().point(), he.target().point()
            from shapely.geometry import LineString
            d = LineString([(float(a.x()), float(a.y())), (float(b.x()), float(b.y()))]).distance(q)
            if best is None or d < best[0]: best = (d, he)
        return best[1] if best and best[0] < 1e-6 * self.scale else None

    def _interior_query(self, x: float, y: float):
        q = Point(x, y)
        if self._prep.contains(q): return q
        eps = 1e-8 * self.scale; best = None       # vertex / boundary point: nudge inward (VGAGP used 1e-8 on unit coords)
        for ang in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            c = Point(x + eps * math.cos(ang), y + eps * math.sin(ang))
            if self._prep.contains(c):
                d = self.S.boundary.distance(c)
                if best is None or d > best[0]: best = (d, c)
        return best[1] if best else None

    def _vis_from_halfedge(self, qx: float, qy: float, he):
        try: vx = self.tev.compute_visibility(sg.Point2(qx, qy), he)
        except Exception: return None
        pts = [(float(v.point().x()), float(v.point().y())) for v in vx.vertices]
        if len(pts) < 3: return None
        vp = Polygon(pts); return vp if vp.is_valid else vp.buffer(0)

    def visibility_polygon(self, x: float, y: float):
        """Shapely polygon visible from (x, y), or None if the point is outside the free space.
        Vertices are handled exactly (halfedge query); other boundary points are nudged inward."""
        hes = self._vertex_he.get(self._key(x, y))
        if hes is None:                                   # snap points within 1e-7*scale of a polygon vertex onto it (TEV is unreliable that close)
            j = self._vtree.query([float(x), float(y)])[1] if self._vtree is not None else None
            if j is not None and np.hypot(*(self._verts[j] - [float(x), float(y)])) < 1e-7 * self.scale:
                x, y = self._verts[j]; hes = self._vertex_he.get(self._key(x, y))
        if hes is not None and len(hes) > 1:          # pinch vertex: union of the visibility from each free sector
            parts = [self._vis_from_halfedge(float(h.target().point().x()), float(h.target().point().y()), h) for h in hes]
            parts = [q for q in parts if q is not None]
            return unary_union(parts) if parts else None
        he = hes[0] if hes else None
        if he is None and self.S.boundary.distance(Point(x, y)) < 1e-7 * self.scale:
            he = self._edge_halfedge(x, y)          # point on a boundary edge: exact query on that halfedge
        if he is not None:
            # snap the query exactly onto the halfedge segment so CGAL accepts it
            a, b = he.source().point(), he.target().point(); ax, ay, bx, by = float(a.x()), float(a.y()), float(b.x()), float(b.y())
            if self._key(x, y) in self._vertex_he: qx, qy = float(he.target().point().x()), float(he.target().point().y())   # exact vertex, not the (possibly rounded) input
            else:
                t = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / max((bx - ax) ** 2 + (by - ay) ** 2, 1e-300); t = min(max(t, 0.0), 1.0)
                qx, qy = ax + t * (bx - ax), ay + t * (by - ay)
            try:
                vx = self.tev.compute_visibility(sg.Point2(qx, qy), he)
            except Exception:
                q = self._interior_query(x, y)
                if q is None: return None
                sq = sg.Point2(q.x, q.y); vx = self.tev.compute_visibility(sq, self.arr.find(sq))
        else:
            q = self._interior_query(x, y)
            if q is None: return None
            sq = sg.Point2(q.x, q.y); face = self.arr.find(sq)
            if face is None or not hasattr(face, "is_unbounded") or face.is_unbounded(): return None
            vx = self.tev.compute_visibility(sq, face)
        pts = [(float(v.point().x()), float(v.point().y())) for v in vx.vertices]
        if len(pts) < 3: return None
        vp = Polygon(pts)
        return vp if vp.is_valid else vp.buffer(0)

    def coverage(self, guards: np.ndarray) -> float:
        """Exact covered-area fraction of a set of guard points (k, 2)."""
        polys = [self.visibility_polygon(x, y) for x, y in np.asarray(guards, dtype=np.float64).reshape(-1, 2)]
        polys = [p for p in polys if p is not None and not p.is_empty]
        if not polys: return 0.0
        return float(unary_union(polys).intersection(self.S).area / self.area)

    def sees(self, x: float, y: float, witnesses: np.ndarray) -> np.ndarray:
        """Boolean mask over witness points (M, 2) visible from (x, y)."""
        vp = self.visibility_polygon(x, y)
        if vp is None: return np.zeros(len(witnesses), dtype=bool)
        return shapely.contains_xy(vp, witnesses[:, 0], witnesses[:, 1]) | shapely.intersects_xy(vp.boundary.buffer(1e-7 * self.scale), witnesses[:, 0], witnesses[:, 1])

def sample_witnesses(poly: PolygonWithHoles, M: int, seed: int) -> np.ndarray:
    """M uniform interior points (rejection sampling in the bbox), fixed per (polygon, seed)."""
    rng = np.random.default_rng(seed); S = poly.to_shapely(); mn, mx = poly.bbox(); out = []
    while sum(len(o) for o in out) < M:
        xs = rng.uniform(mn[0], mx[0], 4 * M); ys = rng.uniform(mn[1], mx[1], 4 * M)
        ok = shapely.contains_xy(S, xs, ys); out.append(np.column_stack([xs[ok], ys[ok]]))
    return np.vstack(out)[:M]

