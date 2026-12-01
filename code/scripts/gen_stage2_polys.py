"""Stage 2 v2 training polygons: rough random orthogonal polygons (biased Eden growth on an integer grid, holes filled)
and random simple polygons (concave hull of uniform points), n in [200, 1000]. Validity is re-checked after the
.pol round trip; content hashes are checked against every AGPIL split. Output: $PGAGP_CACHE/tmp/stage2_gen/*.pol"""
import sys, os, glob, csv, numpy as np, shapely
from shapely.geometry import box, Polygon, MultiPoint
from shapely.ops import unary_union
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.geometry.polygon import PolygonWithHoles, write_pol, read_pol
from pgagp.oracle.discvis import poly_hash
OUT = "/mnt/hdd/research/MLAG/pgagp/tmp/stage2_gen"; os.makedirs(OUT, exist_ok=True)
def ortho(ncells, beta, rng):
    side = int(6 * np.sqrt(ncells)) + 4; occ = np.zeros((side, side), np.int8); nb = np.zeros((side, side), np.int8); c = side // 2
    def mark(x, y):
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)): nb[x+dx, y+dy] += 1
    occ[c, c] = 1; cells = [(c, c)]; mark(c, c); front = {(c+1,c),(c-1,c),(c,c+1),(c,c-1)}
    while len(cells) < ncells:
        F = list(front); w = np.exp(-beta * np.array([nb[x, y] for x, y in F], float)); x, y = F[rng.choice(len(F), p=w / w.sum())]; front.discard((x, y))
        if not (2 <= x < side - 2 and 2 <= y < side - 2): continue
        occ[x, y] = 1; cells.append((x, y)); mark(x, y)
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
            if not occ[x+dx, y+dy]: front.add((x+dx, y+dy))
    return Polygon(unary_union([box(x, y, x + 1, y + 1) for x, y in cells]).exterior).simplify(0)
def simple(m, ratio, rng):
    H = shapely.concave_hull(MultiPoint(rng.uniform(0, 1000, (m, 2))), ratio=ratio, allow_holes=False)
    return Polygon(H.exterior).simplify(0) if H.geom_type == "Polygon" else None
known = set()
for s in ["train", "dev", "test", "large"]: known |= {r["hash"] for r in csv.DictReader(open(f"/mnt/hdd/research/MLAG/pgagp/agsol/labels_{s}.csv"))}
rng = np.random.default_rng(20261010); made = {"ortho": 0, "simple": 0}; seen = set(); tries = 0
while (made["ortho"] < 300 or made["simple"] < 300) and tries < 5000:
    tries += 1; kind = "ortho" if made["ortho"] < 300 and (made["simple"] >= 300 or rng.random() < 0.5) else "simple"; target = int(rng.integers(200, 1001))
    G = ortho(int(target / 0.37), 2.0, rng) if kind == "ortho" else simple(int(target / 0.95), 0.02, rng)
    if G is None or not G.is_valid: continue
    xy = np.asarray(G.exterior.coords)[:-1]; n = len(xy)
    if not (200 <= n <= 1000): continue
    P = PolygonWithHoles(xy, [], f"{kind}-{n}-{made[kind]}").oriented(); path = os.path.join(OUT, f"gen{kind}-{n}-{made[kind]}.pol")
    write_pol(P, path, denom=1 if kind == "ortho" else 10); Q = read_pol(path)
    if not Q.to_shapely().is_valid or Q.n_total != n: os.remove(path); continue
    h = poly_hash(Q)
    if h in known or h in seen: os.remove(path); continue
    seen.add(h); made[kind] += 1
print(made, "tries", tries, "files", len(glob.glob(OUT + "/*.pol")))
