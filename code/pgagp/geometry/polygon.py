"""Polygon with holes: .pol I/O (AGPIL / AGPPG / Tvrdja format), orientation, normalization.

.pol format (one line): n x1 y1 ... xn yn [k  m1 x y ... | m2 x y ... | ...]
Coordinates are rationals 'p/q' (or plain numbers). Boundary CCW, holes CW after normalization.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
import numpy as np

def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

@dataclass
class PolygonWithHoles:
    outer: np.ndarray                      # (n0, 2) float64, CCW
    holes: list = field(default_factory=list)   # list of (mi, 2) float64, CW
    name: str = ""
    raw_tokens: list = field(default_factory=list)   # exact rational strings as read (for byte-exact write-back)

    # --- derived -------------------------------------------------------
    @property
    def n_outer(self) -> int: return len(self.outer)
    @property
    def n_total(self) -> int: return len(self.outer) + sum(len(h) for h in self.holes)
    @property
    def rings(self) -> list: return [self.outer] + list(self.holes)
    def all_points(self) -> np.ndarray:
        return np.vstack(self.rings) if self.holes else self.outer.copy()
    def ring_index(self) -> np.ndarray:
        """ring id per point in all_points(): 0 = outer, k = k-th hole."""
        return np.concatenate([np.full(len(r), i) for i, r in enumerate(self.rings)])
    def area(self) -> float:
        return _signed_area(self.outer) + sum(_signed_area(h) for h in self.holes)  # holes are CW -> negative
    def bbox(self):
        p = self.all_points(); return p.min(0), p.max(0)
    def normalized(self) -> "PolygonWithHoles":
        """Per-polygon min-max normalization to [0,1]^2 over all points (VGAGP convention)."""
        mn, mx = self.bbox(); den = np.where(mx - mn == 0, 1.0, mx - mn)
        f = lambda r: (r - mn) / den
        return PolygonWithHoles(f(self.outer), [f(h) for h in self.holes], self.name)
    def to_shapely(self):
        from shapely.geometry import Polygon
        P = Polygon(self.outer, [h for h in self.holes])
        return P if P.is_valid else P.buffer(0)

    # --- orientation ---------------------------------------------------
    def oriented(self) -> "PolygonWithHoles":
        outer = self.outer if _signed_area(self.outer) > 0 else self.outer[::-1].copy()
        holes = [h if _signed_area(h) < 0 else h[::-1].copy() for h in self.holes]
        return PolygonWithHoles(outer, holes, self.name, self.raw_tokens)

# --- I/O ------------------------------------------------------------------
def _parse_num(tok: str) -> float:
    return float(Fraction(tok)) if "/" in tok else float(tok)

def read_pol(path) -> PolygonWithHoles:
    path = Path(path); tok = path.read_text().split(); i = 0
    def ring(k):
        nonlocal i
        arr = np.array([[_parse_num(tok[i + 2*j]), _parse_num(tok[i + 2*j + 1])] for j in range(k)], dtype=np.float64)
        i += 2 * k; return arr
    n = int(tok[i]); i += 1; outer = ring(n); holes = []
    if i < len(tok):
        k = int(tok[i]); i += 1
        for _ in range(k):
            m = int(tok[i]); i += 1; holes.append(ring(m))
    assert i == len(tok), f"{path.name}: trailing tokens ({len(tok)-i})"
    return PolygonWithHoles(outer, holes, path.stem, tok).oriented()

def _fmt(v: float, denom: int) -> str:
    return f"{int(round(v * denom))}/{denom}"

def write_pol(poly: PolygonWithHoles, path, denom: int = 10) -> None:
    """Write with rational coordinates at 1/denom resolution (default decimetres)."""
    parts = [str(poly.n_outer)] + [f"{_fmt(x, denom)} {_fmt(y, denom)}" for x, y in poly.outer]
    parts.append(str(len(poly.holes)))
    for h in poly.holes:
        parts.append(str(len(h))); parts += [f"{_fmt(x, denom)} {_fmt(y, denom)}" for x, y in h]
    Path(path).write_text(" ".join(parts) + "\n")

def read_solution_vertex(path) -> list:
    """AGPIL .solution: line 1 '# solutions N', line 2 = one optimal vertex-guard set (indices)."""
    lines = Path(path).read_text().splitlines()
    return [int(x) for x in lines[1].split()] if len(lines) >= 2 else []

def read_agsol_sol(path) -> np.ndarray:
    """AGSol .sol: line 1 = instance path, line 2 = 'k x1 y1 ... xk yk' (rationals). Returns (k,2)."""
    lines = Path(path).read_text().splitlines(); tok = lines[1].split(); k = int(tok[0])
    return np.array([[_parse_num(tok[1 + 2*j]), _parse_num(tok[2 + 2*j])] for j in range(k)], dtype=np.float64)

