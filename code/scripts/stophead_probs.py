"""Stop probabilities of a stop-head checkpoint along the frozen policy's order, one JSON line per polygon.
One greedy rollout per polygon with the end-of-sequence action disabled, as in scripts/stophead_sweep.py (same batches
per shard, same cap), but the whole sequence p_0..p_k is kept. Coverage is monotone in the prefix length, so a stop at
j guards reaches the target exactly when j >= k99_exact. Hence the pass rate and the guard ratio of ANY threshold follow
from p and k99_exact without further visibility. k99_exact is computed here with the exact oracle (--exact 1, bisection)
or taken from an existing sweep of the same frozen policy (scripts/stophead_calibration.py does the join).
  python scripts/stophead_probs.py --ckpt runs/stophead_attn_seed1234/best.pt --split dev --exact 1 --shard 0/4"""
import sys, os, time, argparse, json, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy, arch_kwargs
from pgagp.train.po_bt import to_dev

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.99); ap.add_argument("--frac", type=float, default=0.45); ap.add_argument("--shard", default="0/1"); ap.add_argument("--tag", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--exact", type=int, default=0); a = ap.parse_args()
    si, ns = map(int, a.shard.split("/")); dev = "cuda" if torch.cuda.is_available() else "cpu"; ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    pol = PointGuardPolicy(P=ck["P"], **arch_kwargs(ck), use_hops=bool(ck.get("use_hops", False)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False)), ce=True).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
    ds = GraphDataset(a.split, level=a.level, limit=a.limit)
    idx = [j for j in range(len(ds)) if j % ns == si]; tag = a.tag or os.path.basename(os.path.dirname(a.ckpt))
    out = CACHE / "eval" / (f"stopprobs_{tag}_{a.split}" + (f"_shard{si}" if ns > 1 else "") + ".jsonl")
    if a.exact:
        from pgagp.geometry.polygon import read_pol
        from pgagp.oracle.visibility import VisibilityOracle
    order = sorted(idx, key=lambda j: ds[j].T); batches = []; cur = []
    for j in order:                                      # the batches of stophead_sweep.py
        if cur and ((len(cur) + 1) * ds[j].T > 12000 or len(cur) >= 64): batches.append(cur); cur = []
        cur.append(j)
    if cur: batches.append(cur)
    n = 0; t0 = time.time()
    with torch.no_grad(), open(out, "w") as fh:
        for bi_, idxs in enumerate(batches):
            gs = [ds[j] for j in idxs]; b = to_dev(collate(gs), dev); ms = int(a.frac * max(g.T for g in gs)) + 2 + (max(g.holes for g in gs) // 3)
            tris, poss, _, k = pol.rollout(b, K=1, greedy=True, max_steps=ms)
            P = torch.sigmoid(pol.stop_logit).cpu().numpy(); T_ = tris.cpu().numpy(); Ps = poss.cpu().numpy()
            for bi, g in enumerate(gs):
                t, p = T_[bi], Ps[bi]; m = t >= 0; kk = int(m.sum())
                row = dict(file=g.name, hash=g.hash, n=g.n, T=g.T, opt_pg=g.opt_pg, k_cap=kk, p=[round(float(x), 5) for x in P[bi][:kk + 1]])
                if a.exact:
                    O = VisibilityOracle(read_pol(str(DATASET_PATH / a.split / (g.name + ".pol")))); xy_all = g.position_xy()[t[m], p[m]]; cache = {}
                    def cov(j):
                        if j not in cache: cache[j] = float(O.coverage(xy_all[:j])) if j > 0 else 0.0
                        return cache[j]
                    lo, hi = 0, kk
                    if cov(kk) >= a.tau:
                        while hi - lo > 1:
                            mid = (lo + hi) // 2
                            if cov(mid) >= a.tau: hi = mid
                            else: lo = mid
                        row["k99_exact"] = hi
                    else: row["k99_exact"] = -1
                    row["cov_cap"] = round(cov(kk), 6)
                fh.write(json.dumps(row) + "\n"); n += 1
            if bi_ % 5 == 0: print(f"{n}/{len(idx)} {time.time()-t0:.0f}s", flush=True)
    print(f"done {n} -> {out}")

if __name__ == "__main__": main()
