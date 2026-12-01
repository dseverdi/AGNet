"""Instance-specific tabular Q-learning for camera placement on a discretised grid of one polygon (Tvrdja).
Reconstruction of the grid-Q-learning approach: candidate cells = square grid (spacing h) inside the polygon; witnesses = finer
grid; each cell's exact visibility (CGAL) is computed once. Episode = sequential placement; state = (step t, coverage bucket);
action = unused cell; reward = marginal witness coverage - cost per camera; terminal at witness coverage >= target or K_max.
Greedy read-out of the learned Q table is scored with the exact oracle (coverage; guards to exact 0.99 / 1.0 with reverse-delete).
Usage: DEV=cpu python scripts/tvrdja_qlearning.py --pol <file> --opt_pg 49 --h 10 --wh 5 --episodes 30000 --seeds 1234,11,22"""
import sys, os, json, time, argparse, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import shapely
from shapely.ops import unary_union
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.config import CACHE
from pgagp.eval.baselines import complete_exact

def grid_points(S, bbox, h, inset=0.0):
    (x0, y0), (x1, y1) = bbox; xs = np.arange(x0 + h / 2, x1, h); ys = np.arange(y0 + h / 2, y1, h)
    X, Y = np.meshgrid(xs, ys); P = np.column_stack([X.ravel(), Y.ravel()])
    ok = shapely.contains_xy(S, P[:, 0], P[:, 1]) if inset <= 0 else shapely.contains_xy(S.buffer(-inset), P[:, 0], P[:, 1])
    return P[ok]

def exact_cov(O, vps, idx): return float(unary_union([vps[i] for i in idx]).intersection(O.S).area / O.area) if len(idx) else 0.0

def reverse_delete(O, vps, idx, tol=1e-9):
    idx = list(idx); full = unary_union([vps[i] for i in idx]).area
    for i in reversed(list(idx)):
        others = [j for j in idx if j != i]
        if others and full - unary_union([vps[j] for j in others]).area <= tol * O.area: idx = others
    return idx

def readout(Q, V, target, kmax, nb):
    """Greedy read-out: at each step pick argmax Q[t, bucket] over unused cells until witness coverage >= target."""
    covered = np.zeros(V.shape[1], bool); used = np.zeros(V.shape[0], bool); seq = []
    for t in range(kmax):
        b = min(int(covered.mean() * nb), nb - 1); q = Q[t, b].copy(); q[used] = -np.inf; a = int(np.argmax(q))
        seq.append(a); used[a] = True; covered |= V[a]
        if covered.mean() >= target: break
    return seq

def train(V, target, kmax, nb, episodes, seed, alpha=0.1, gamma=1.0, cost=0.0, eps0=0.3, eps1=0.02):
    rng = np.random.default_rng(seed); C, M = V.shape; Q = np.zeros((kmax, nb, C), np.float32); hist = []
    for ep in range(episodes):
        eps = eps0 + (eps1 - eps0) * ep / max(1, episodes - 1)
        covered = np.zeros(M, bool); used = np.zeros(C, bool); cov = 0.0
        for t in range(kmax):
            b = min(int(cov * nb), nb - 1)
            if rng.random() < eps: a = int(rng.choice(np.flatnonzero(~used)))
            else: q = Q[t, b].copy(); q[used] = -np.inf; a = int(np.argmax(q))
            used[a] = True; new = covered | V[a]; ncov = new.mean(); r = (ncov - cov) - cost; covered = new
            done = ncov >= target or t == kmax - 1
            if done: tgt = r
            else:
                b2 = min(int(ncov * nb), nb - 1); q2 = Q[t + 1, b2].copy(); q2[used] = -np.inf; tgt = r + gamma * float(q2.max())
            Q[t, b, a] += alpha * (tgt - Q[t, b, a]); cov = ncov
            if done: break
        if ep % 1000 == 0: hist.append((ep, t + 1, round(cov, 4)))
    return Q, hist

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pol", required=True); ap.add_argument("--opt_pg", type=int, default=0); ap.add_argument("--h", type=float, default=10.0); ap.add_argument("--wh", type=float, default=5.0)
    ap.add_argument("--episodes", type=int, default=30000); ap.add_argument("--seeds", default="1234,11,22"); ap.add_argument("--target", type=float, default=0.99); ap.add_argument("--kmax", type=int, default=150); ap.add_argument("--nb", type=int, default=20); ap.add_argument("--cost", type=float, default=0.0); ap.add_argument("--tag", default="tvrdja_s4")
    a = ap.parse_args(); P = read_pol(a.pol); O = VisibilityOracle(P); S = P.to_shapely(); bbox = P.bbox()
    cells = grid_points(S, bbox, a.h, inset=1e-6); W = grid_points(S, bbox, a.wh)
    print(f"cells {len(cells)} (h={a.h}), witnesses {len(W)} (wh={a.wh}), area {O.area:.1f}", flush=True)
    t0 = time.time(); vps = []; V = np.zeros((len(cells), len(W)), bool)
    for i, (x, y) in enumerate(cells):
        vp = O.visibility_polygon(x, y); vps.append(vp if vp is not None else shapely.Polygon())
        if vp is not None: V[i] = shapely.contains_xy(vp, W[:, 0], W[:, 1])
    print(f"visibility of {len(cells)} cells in {time.time()-t0:.0f}s; mean cell sees {V.mean():.3f} of witnesses", flush=True)
    out = dict(pol=a.pol, opt_pg=a.opt_pg, h=a.h, wh=a.wh, n_cells=len(cells), n_witnesses=len(W), episodes=a.episodes, target=a.target, kmax=a.kmax, seeds={})
    # full-information greedy on the same grid (reference for what the discretisation allows)
    covered = np.zeros(len(W), bool); g = []
    while covered.mean() < a.target and len(g) < a.kmax:
        gain = (V & ~covered).sum(1); i = int(np.argmax(gain)); g.append(i); covered |= V[i]
    gcov = exact_cov(O, vps, g); grm = reverse_delete(O, vps, g)
    out["grid_greedy"] = dict(k=len(g), witness_cov=float(covered.mean()), exact_cov=gcov, k_after_removal=len(grm))
    print("grid greedy", out["grid_greedy"], flush=True)
    for s in [int(x) for x in a.seeds.split(",")]:
        t1 = time.time(); Q, hist = train(V, a.target, a.kmax, a.nb, a.episodes, s, cost=a.cost); seq = readout(Q, V, a.target, a.kmax, a.nb)
        print(f'seed {s}: trained in {time.time()-t1:.0f}s, read-out k={len(seq)}, hist tail {hist[-3:]}', flush=True)
        wc = float(np.any(V[seq], axis=0).mean()); ec = exact_cov(O, vps, seq)
        # continue the read-out with the exact oracle to 0.99 / 1.0 (same post-processing as Stage 5), then reverse-delete
        def vis_stop(target):
            used = np.zeros(len(cells), bool); covered = np.zeros(len(W), bool); chosen = []; U = shapely.Polygon()
            for t in range(min(a.kmax, Q.shape[0])):
                b = min(int(covered.mean() * a.nb), a.nb - 1); q = Q[t, b].copy(); q[used] = -np.inf; i = int(np.argmax(q)); chosen.append(i); used[i] = True; covered |= V[i]; U = U.union(vps[i])
                if U.intersection(O.S).area / O.area >= (target - 1e-9 if target >= 1 else target): return chosen, True
            # sequence exhausted below target: same exact completion as Stage 5 (uncovered-region witnesses, greedy)
            return complete_exact(O, cells, chosen, V, tol=(1e-9 if target >= 1 else 1 - target)), False
        c99, ok99 = vis_stop(0.99); c100, ok100 = vis_stop(1.0); r99 = reverse_delete(O, vps, c99); r100 = reverse_delete(O, vps, c100)
        res = dict(k_readout=len(seq), witness_cov=wc, exact_cov=ec, k_rm=len(reverse_delete(O, vps, seq)), vs99_k=len(c99), vs99_from_Q=ok99, vs99rm_k=len(r99), vs99rm_cov=exact_cov(O, vps, r99), vs100_k=len(c100), vs100_from_Q=ok100, vs100rm_k=len(r100), vs100rm_cov=exact_cov(O, vps, r100), train_secs=round(time.time()-t1), hist_tail=hist[-3:])
        out["seeds"][s] = res; print("seed", s, res, flush=True)
    p = CACHE / "eval" / f"tvrdja_qlearning_{a.tag}_h{int(a.h)}.json"; json.dump(out, open(p, "w"), indent=1, default=float); print("->", p)
