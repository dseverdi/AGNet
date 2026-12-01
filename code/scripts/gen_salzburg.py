"""Generate an out-of-generator test split with the Salzburg generators (Eder et al. 2020): 4 classes x 100 polygons,
n stratified over [20,198] (training range). Classes: sgrid = srpg aligned (orthogonal), spert = srpg perturbed+smoothed,
r2opt = rpg 2-opt on random points, rgrow = rpg growth on random points. Output: $DATASET_PATH/salzburg/<class>-<n>-<id>.pol"""
import os, sys, subprocess, numpy as np
sys.path.insert(0, os.path.expanduser("~/Radno/MLAG/code/PGAGP"))
from pgagp.geometry.polygon import PolygonWithHoles, write_pol
S = "/mnt/hdd/research/MLAG/salzburg"; SRPG = f"{S}/genpoly-srpg/srpg"; RPG = f"{S}/genpoly-rpg/build/src/rpg"
OUT = os.path.join(os.environ["DATASET_PATH"], "salzburg"); os.makedirs(OUT, exist_ok=True); TMP = f"{S}/tmp"; os.makedirs(TMP, exist_ok=True)
BINS = [(20, 40), (40, 60), (60, 80), (80, 100), (100, 120), (120, 140), (140, 160), (160, 180), (180, 199)]; PER_BIN = [11, 11, 11, 11, 11, 11, 11, 11, 12]
def read_line(path):
    tok = open(path).read().split(); n = int(tok[0]); pts = np.array(tok[1:1 + 2 * n], float).reshape(n, 2) if len(tok) >= 1 + 2 * n else None
    if pts is None: return None
    rest = np.array(tok[1 + 2 * n:], float)
    if len(rest) >= 2 and np.allclose(rest[:2], pts[0]): pass
    if np.allclose(pts[0], pts[-1]): pts = pts[:-1]
    return pts
def seg_inter(a, b, c, d):
    def orient(p, q, r): return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    def on_seg(p, q, r):   # r collinear with pq: is r within the bounding box of pq?
        return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 != 0 and o2 != 0 and o3 != 0 and o4 != 0: return (o1 != o2) and (o3 != o4)
    if o1 == 0 and on_seg(a, b, c): return True
    if o2 == 0 and on_seg(a, b, d): return True
    if o3 == 0 and on_seg(c, d, a): return True
    if o4 == 0 and on_seg(c, d, b): return True
    return False
def is_simple(P):
    n = len(P)
    if len(np.unique(P, axis=0)) != n: return False
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1): continue
            if seg_inter(P[i], P[(i + 1) % n], P[j], P[(j + 1) % n]): return False
    # no three consecutive collinear
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) < 1e-12: return False
    return True
def to_int(P, scale):
    Q = np.round(P * scale).astype(np.int64).astype(float); return Q
def gen_srpg(seed, Nx, Ny, pct, perturb):
    f = f"{TMP}/srpg_{seed}.line"; args = [SRPG, "--Nx", str(Nx), "--Ny", str(Ny), "--percent", str(pct), "--seed", str(seed), "--output", f] + (["--perturb", "--smooth", "1"] if perturb else ["--aligned"])
    try: subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    except subprocess.TimeoutExpired: return None
    P = read_line(f) if os.path.exists(f) else None
    if P is None: return None
    return to_int(P, 1 if not perturb else 1000)
def gen_rpg(seed, n, algo):
    f = f"{TMP}/rpg_{seed}"
    try: subprocess.run([RPG, "--random", str(n), "--algo", algo, "--format", "line", "--output", f, "--seed", str(seed)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    except subprocess.TimeoutExpired: return None
    P = read_line(f + ".line") if os.path.exists(f + ".line") else None
    if P is None: return None
    return to_int(P, 10000)
rng = np.random.default_rng(2026); written = {}
for cls in ["sgrid", "spert", "r2opt", "rgrow"]:
    counts = [0] * len(BINS); seed = 1; tries = 0; written[cls] = 0
    while sum(counts) < sum(PER_BIN) and tries < 20000:
        tries += 1; seed += 1
        if cls in ("sgrid", "spert"):
            # target an unfilled bin: n ~ c * Nx*Ny*pct (c ~ 0.67 aligned, ~0.9 perturbed+smoothed; calibrated on probes)
            open_bins = [k for k in range(len(BINS)) if counts[k] < PER_BIN[k]]; b = int(rng.choice(open_bins))
            n_t = float(rng.integers(BINS[b][0], BINS[b][1])); pct = float(rng.choice([0.2, 0.3, 0.4, 0.5]))
            cells = n_t / ((0.9 if cls == "spert" else 0.67) * pct) * float(rng.uniform(0.8, 1.25))
            Nx = max(5, int(round(np.sqrt(cells) * float(rng.uniform(0.75, 1.3))))); Ny = max(5, int(round(cells / Nx)))
            P = gen_srpg(seed, Nx, Ny, pct, cls == "spert")
        else:
            b = int(rng.integers(0, len(BINS))); n = int(rng.integers(BINS[b][0], BINS[b][1])); P = gen_rpg(seed, n, "2opt" if cls == "r2opt" else "growth")
        if P is None: continue
        n = len(P); b = next((k for k, (lo, hi) in enumerate(BINS) if lo <= n < hi), None)
        if b is None or counts[b] >= PER_BIN[b]: continue
        if not is_simple(P): continue
        poly = PolygonWithHoles(P, [], f"{cls}-{n}-{seed}", None).oriented()
        write_pol(poly, os.path.join(OUT, f"{cls}-{n}-{seed}.pol"), denom=1); counts[b] += 1; written[cls] += 1
    print(cls, written[cls], "tries", tries, "bins", counts, flush=True)
print(len(os.listdir(OUT)), "files")
