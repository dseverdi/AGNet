"""Instance-specific learning baselines on the policy's own candidate set (reviewer request: reinforcement-learning and
evolutionary baselines). Both methods read the cached candidate-by-witness visibility matrix V of the polygon, which the
geometry-only policy never sees, and both are trained separately on every polygon.
  ql : tabular Q-learning; the loop of scripts/tvrdja_qlearning.py with the candidate set in place of the grid cells.
       State (step t, covered-fraction bucket), action = unused candidate, epsilon-greedy, episode cap kmax = int(0.34 T) + 2
       (the policy's episode cap). Reward 'ours' is the policy's training reward paid per step:
       r_t = min(cov_t, tau) - min(cov_{t-1}, tau) - lam / n, and - rho (tau - cov) when an episode ends short of tau.
       Reward 'plain' is the marginal witness coverage alone (the setting of the Tvrdja reconstruction, cost 0).
  ga : genetic algorithm for set covering after Beasley and Chu (1996) with unit costs; the cover target is --cover_tau of the
       witnesses (default 1.0, full witness coverage, as for the greedy-with-visibility row of Stage 5):
       steady state, binary tournament, fusion crossover, bit-flip mutation, greedy feasibility operator, removal of
       redundant guards, replacement of a member that is not better than the population mean.
  wg : greedy with visibility stopped at witness coverage --cover_tau (reference with the same objective as ga; at 1.0 it
       is the wgreedy row of stage5_split.py and must reproduce it).
Scoring uses the Stage 5 functions unchanged: own stop -> exact coverage and reverse-delete; oracle cut at exact coverage 0.99
(greedy completion if the sequence ends short) and reverse-delete.
Output: $PGAGP_CACHE/eval/learned_baselines_<tag>_<split>[_s<i>of<k>].csv ; the default tag is 'smoke'.
  python scripts/learned_baselines.py --split test --stride 5 --exclude_dups $E/test_dup_hashes.txt --tag T366 [--shard 0/6]"""
import sys, os, csv, time, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.discvis import build, greedy, poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from stage5_split import Vis, pipeline, CORE

# ---------------------------------------------------------------- tabular Q-learning
def ql_train(V, n, tau, kmax, nb, episodes, seed, reward="ours", lam=1.0, rho=3.0, alpha=0.1, gamma=1.0, eps0=0.3, eps1=0.02):
    rng = np.random.default_rng(seed); C, M = V.shape; Q = np.zeros((kmax, nb, C), np.float32); tail = []
    for ep in range(episodes):
        eps = eps0 + (eps1 - eps0) * ep / max(1, episodes - 1)
        covered = np.zeros(M, bool); used = np.zeros(C, bool); cov = 0.0
        for t in range(kmax):
            b = min(int(cov * nb), nb - 1)
            if rng.random() < eps: a = int(rng.choice(np.flatnonzero(~used)))
            else: q = Q[t, b].copy(); q[used] = -np.inf; a = int(np.argmax(q))
            used[a] = True; covered |= V[a]; ncov = float(covered.mean()); done = ncov >= tau or t == kmax - 1
            if reward == "ours":
                r = min(ncov, tau) - min(cov, tau) - lam / n
                if done and ncov < tau: r -= rho * (tau - ncov)
            else: r = ncov - cov
            if done: tgt = r
            else:
                b2 = min(int(ncov * nb), nb - 1); q2 = Q[t + 1, b2].copy(); q2[used] = -np.inf; tgt = r + gamma * float(q2.max())
            Q[t, b, a] += alpha * (tgt - Q[t, b, a]); cov = ncov
            if done: break
        if ep >= episodes - 200: tail.append((t + 1, cov))
    return Q, tail

def ql_readout(Q, V, tau, nb):
    """Greedy read-out for all kmax steps; k_own is the first step at which witness coverage reaches tau (kmax if never)."""
    C, M = V.shape; kmax = Q.shape[0]; covered = np.zeros(M, bool); used = np.zeros(C, bool); seq = []; k_own = None
    for t in range(kmax):
        b = min(int(covered.mean() * nb), nb - 1); q = Q[t, b].copy(); q[used] = -np.inf; a = int(np.argmax(q))
        seq.append(a); used[a] = True; covered |= V[a]
        if k_own is None and covered.mean() >= tau: k_own = t + 1
    return seq, (kmax if k_own is None else k_own), k_own is not None

# ---------------------------------------------------------------- genetic algorithm (set covering, unit costs)
def ga_repair(mask, cnt, V, need, coverable, rng, greedy_pick=True):
    """Add guards until `need` witnesses are covered: take an uncovered witness at random and, among the candidates that see
    it, the one that covers most uncovered witnesses (greedy_pick) or a random one (initial population)."""
    while int((cnt > 0).sum()) < need:
        unc = (cnt == 0) & coverable; ui = np.flatnonzero(unc)
        if len(ui) == 0: break
        w = int(rng.choice(ui)); cand = np.flatnonzero(V[:, w] & ~mask)
        if len(cand) == 0: coverable = coverable.copy(); coverable[w] = False; continue
        j = int(cand[int(np.argmax(V[cand][:, ui].sum(1)))]) if greedy_pick else int(rng.choice(cand))
        mask[j] = True; cnt += V[j]

def ga_prune(mask, cnt, V, need, rng):
    """Remove guards, in random order, whose removal keeps `need` witnesses covered."""
    for j in rng.permutation(np.flatnonzero(mask)):
        c2 = cnt - V[j]
        if int((c2 > 0).sum()) >= need: mask[j] = False; cnt[:] = c2

def ga_cover(V, tau, seed, pop=100, children=5000, mut=2):
    rng = np.random.default_rng(seed); C, M = V.shape; coverable = V.any(0); need = min(int(np.ceil(tau * M - 1e-9)), int(coverable.sum()))
    P = np.zeros((pop, C), bool); F = np.zeros(pop, int)
    for i in range(pop):
        m = np.zeros(C, bool); cnt = np.zeros(M, np.int32); ga_repair(m, cnt, V, need, coverable, rng, greedy_pick=False); ga_prune(m, cnt, V, need, rng); P[i] = m; F[i] = int(m.sum())
    f_init = float(F.mean()); dup = 0
    for it in range(children):
        a, b = rng.integers(0, pop, 2); i1 = int(a if F[a] <= F[b] else b); a, b = rng.integers(0, pop, 2); i2 = int(a if F[a] <= F[b] else b)
        p1, p2, f1, f2 = P[i1], P[i2], F[i1], F[i2]
        child = np.where(rng.random(C) < f2 / (f1 + f2), p1, p2)          # fusion: the parent with fewer guards passes its gene more often
        child[p1 == p2] = p1[p1 == p2]
        fl = rng.integers(0, C, mut); child[fl] = ~child[fl]
        cnt = V[child].sum(0).astype(np.int32); ga_repair(child, cnt, V, need, coverable, rng, greedy_pick=True); ga_prune(child, cnt, V, need, rng)
        if (P == child).all(1).any(): dup += 1; continue
        r = int(rng.choice(np.flatnonzero(F >= F.mean()))); P[r] = child; F[r] = int(child.sum())
    best = int(np.argmin(F)); return np.flatnonzero(P[best]).tolist(), dict(pop_init_mean=f_init, pop_final_mean=float(F.mean()), duplicates=dup)

def greedy_order(V, rows):
    """Order a guard set by marginal witness gain (largest first), so that a prefix cut drops the least useful guards."""
    rows = list(rows); covered = np.zeros(V.shape[1], bool); out = []
    while rows:
        i = int(np.argmax([(V[r] & ~covered).sum() for r in rows])); r = rows.pop(i); out.append(r); covered |= V[r]
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--stride", type=int, default=5); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--core_only", type=int, default=1); ap.add_argument("--exclude_dups", default=""); ap.add_argument("--names", default=""); ap.add_argument("--shard", default="0/1"); ap.add_argument("--tag", default="smoke")
    ap.add_argument("--methods", default="ql,ga,wg"); ap.add_argument("--seed", type=int, default=1234); ap.add_argument("--tau", type=float, default=0.99)
    ap.add_argument("--episodes", type=int, default=15000); ap.add_argument("--nb", type=int, default=20); ap.add_argument("--ql_reward", default="ours", choices=["ours", "plain"])
    ap.add_argument("--cover_tau", type=float, default=1.0); ap.add_argument("--ga_pop", type=int, default=100); ap.add_argument("--ga_children", type=int, default=5000); a = ap.parse_args()
    excl = set(open(a.exclude_dups).read().split()) if a.exclude_dups else set(); MT = set(a.methods.split(","))
    ds = GraphDataset(a.split, level=3); sel = sorted(range(len(ds)), key=lambda j: ds[j].name)[::a.stride]       # same selection as stage5_split.py
    sel = [j for j in sel if ds[j].opt_pg > 0 and (not a.core_only or ds[j].name.split("-")[0] in CORE)]
    if a.names: keep = set(a.names.split(",")); sel = [j for j in sel if ds[j].name in keep]
    if a.limit: sel = sel[:a.limit]
    si, sk = map(int, a.shard.split("/")); sel = sel[si::sk]
    from build_discvis import EXTRA; polpath = {os.path.basename(f)[:-4]: f for f in EXTRA.get(a.split, [])}
    p = CACHE / "eval" / f"learned_baselines_{a.tag}_{a.split}{'' if sk == 1 else f'_s{si}of{sk}'}.csv"
    def dump(rows):
        keys = []; [keys.append(k) for r in rows for k in r if k not in keys]
        with open(p, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"polygons {len(sel)} methods {sorted(MT)} seed {a.seed} tau {a.tau} cover_tau {a.cover_tau} episodes {a.episodes} ql_reward {a.ql_reward} ga {a.ga_pop}/{a.ga_children} -> {p}", flush=True)
    rows = []; t0 = time.time()
    for ii, j in enumerate(sel):
        g = ds[j]; P = read_pol(polpath.get(g.name, str(DATASET_PATH / a.split / (g.name + ".pol")))); h = poly_hash(P)
        if h in excl: continue
        O = VisibilityOracle(P); d = build(P, level=3, M=1000, seed=0); xy = d["cand_xy"]; V = g.vis_all(); assert len(xy) == V.shape[0], (len(xy), V.shape)
        vis = Vis(O, xy); kmax = int(0.34 * g.T) + 2; tt = time.time()
        out = dict(name=g.name, hash=h, n=g.n, holes=g.holes, T=g.T, opt_pg=g.opt_pg, fam=g.name.split("-")[0], C=V.shape[0], kmax=kmax, seed=a.seed)
        if "ql" in MT:
            t = time.time(); Q, tail = ql_train(V, g.n, a.tau, kmax, a.nb, a.episodes, a.seed, reward=a.ql_reward); out["ql_train_secs"] = round(time.time() - t, 1)
            seq, k_own, reached = ql_readout(Q, V, a.tau, a.nb); del Q
            out.update(ql_reached_tau=int(reached), ql_tail_len=round(float(np.mean([x[0] for x in tail])), 2), ql_tail_cov=round(float(np.mean([x[1] for x in tail])), 4))
            t = time.time(); pipeline("ql", seq, vis, O, xy, V, out, own=seq[:k_own], targets=("vs99",)); out["ql_post_secs"] = round(time.time() - t, 2)
        if "ga" in MT:
            t = time.time(); best, info = ga_cover(V, a.cover_tau, a.seed, pop=a.ga_pop, children=a.ga_children); out["ga_secs"] = round(time.time() - t, 1)
            out.update(ga_k_witness=len(best), ga_pop_init_mean=round(info["pop_init_mean"], 2), ga_pop_final_mean=round(info["pop_final_mean"], 2), ga_duplicates=info["duplicates"])
            s = greedy_order(V, best); t = time.time(); pipeline("ga", s, vis, O, xy, V, out, own=s, targets=("vs99",)); out["ga_post_secs"] = round(time.time() - t, 2)
        if "wg" in MT:
            s = greedy(V, target=a.cover_tau); out["wg_k_witness"] = len(s); pipeline("wg", s, vis, O, xy, V, out, own=s, targets=("vs99",))
        out["secs"] = round(time.time() - tt, 1); rows.append(out)
        if ii % 10 == 0: dump(rows); print(f"{ii}/{len(sel)} {time.time()-t0:.0f}s  {g.name} T={g.T} C={V.shape[0]} " + " ".join(f"{k}={out[k]}" for k in ("ql_train_secs", "ga_secs") if k in out), flush=True)
    dump(rows); print("done", len(rows), "->", p, flush=True)
    for m in ["ql", "ga", "wg"]:
        if rows and f"{m}_vs99rm_k" in rows[0]:
            print(m, {s: round(float(np.mean([r[f"{m}_{s}_k"] / r["opt_pg"] for r in rows])), 3) for s in ["own", "rm", "vs99", "vs99rm"]}, "own exact cov", round(float(np.mean([r[f"{m}_own_cov"] for r in rows])), 4), "completed", int(sum(r[f"{m}_vs99_completed"] for r in rows)), flush=True)
