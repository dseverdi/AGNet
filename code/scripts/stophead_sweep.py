"""Exact read-out of a stop-head checkpoint: one greedy rollout per polygon with EOS disabled (ce), stop logits recorded;
for each threshold thr the stop is the first state j>=1 with sigmoid(logit_j) > thr; exact CGAL coverage of that prefix.
Also the exact oracle cut (first prefix with exact cov >= tau) for the same order. One row per polygon.
  python scripts/stophead_sweep.py --ckpt runs/stophead_seed1234/best.pt --split test [--shard 0/4] [--tag ...]"""
import sys, os, time, argparse, csv, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy, arch_kwargs
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.visibility import VisibilityOracle
THRS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.99); ap.add_argument("--frac", type=float, default=0.45); ap.add_argument("--shard", default="0/1"); ap.add_argument("--tag", default=""); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    si, ns = map(int, a.shard.split("/")); dev = "cuda" if torch.cuda.is_available() else "cpu"; ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    pol = PointGuardPolicy(P=ck["P"], **arch_kwargs(ck), use_hops=bool(ck.get("use_hops", False)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False)), ce=True).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from build_discvis import EXTRA
    files = EXTRA.get(a.split); ds = GraphDataset(a.split, level=a.level, limit=a.limit, files=files) if files else GraphDataset(a.split, level=a.level, limit=a.limit)
    polpath = {os.path.basename(f)[:-4]: f for f in (files or [])}
    idx = [j for j in range(len(ds)) if j % ns == si]; tag = a.tag or os.path.basename(os.path.dirname(a.ckpt))
    out = CACHE / "eval" / (f"stophead_{tag}_{a.split}" + (f"_shard{si}" if ns > 1 else "") + ".csv")
    rows = []; t0 = time.time()
    order = sorted(idx, key=lambda j: ds[j].T); batches = []; cur = []
    for j in order:
        if cur and ((len(cur) + 1) * ds[j].T > 12000 or len(cur) >= 64): batches.append(cur); cur = []
        cur.append(j)
    if cur: batches.append(cur)
    with torch.no_grad():
        for bi_, idxs in enumerate(batches):
            gs = [ds[j] for j in idxs]; b = to_dev(collate(gs), dev); ms = int(a.frac * max(g.T for g in gs)) + 2 + (max(g.holes for g in gs) // 3)
            tris, poss, _, k = pol.rollout(b, K=1, greedy=True, max_steps=ms)      # EOS disabled (ce), no vis, no stop_thr -> runs to the cap
            P = torch.sigmoid(pol.stop_logit).cpu().numpy(); T_ = tris.cpu().numpy(); Ps = poss.cpu().numpy(); K = k.cpu().numpy()
            for bi, g in enumerate(gs):
                O = VisibilityOracle(read_pol(polpath[g.name] if g.name in polpath else str(DATASET_PATH / a.split / (g.name + ".pol"))))
                t, p = T_[bi], Ps[bi]; m = t >= 0; kk = int(m.sum()); xy_all = g.position_xy()[t[m], p[m]]
                cache = {}
                def cov(j):
                    if j not in cache: cache[j] = float(O.coverage(xy_all[:j])) if j > 0 else 0.0
                    return cache[j]
                row = dict(file=g.name, hash=g.hash, n=g.n, T=g.T, opt_pg=g.opt_pg, k_cap=kk, cov_cap=round(cov(kk), 6))
                # exact oracle cut by bisection (coverage is monotone in the prefix length)
                lo, hi = 0, kk
                if cov(kk) >= a.tau:
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        if cov(mid) >= a.tau: hi = mid
                        else: lo = mid
                    row["k99_exact"] = hi
                else: row["k99_exact"] = -1
                pj = P[bi][:kk + 1]
                for thr in THRS:
                    hit = np.where(pj[1:] > thr)[0]; j = int(hit[0]) + 1 if len(hit) else kk
                    row[f"k_thr{thr}"] = j; row[f"cov_thr{thr}"] = round(cov(j), 6); row[f"stopped_thr{thr}"] = int(len(hit) > 0)
                row["p_at_k99"] = round(float(pj[row["k99_exact"]]), 4) if row["k99_exact"] >= 0 else -1
                rows.append(row)
            if bi_ % 5 == 0: print(f"{len(rows)}/{len(idx)} {time.time()-t0:.0f}s", flush=True)
    with open(out, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    R = [r for r in rows if r["opt_pg"] > 0 and r["k99_exact"] > 0]
    print(f"done {len(rows)} -> {out}")
    for thr in THRS:
        kk = np.array([r[f"k_thr{thr}"] for r in R]); cv = np.array([r[f"cov_thr{thr}"] for r in R]); o = np.array([r["opt_pg"] for r in R]); k99 = np.array([r["k99_exact"] for r in R])
        print(f"thr {thr}: gate {np.mean(cv>=a.tau):.3f} k/OPT {np.mean(kk/o):.3f} k/k99 {np.mean(kk/k99):.3f} stopped {np.mean([r[f'stopped_thr{thr}'] for r in R]):.3f}")
    print(f"oracle cut k99/OPT {np.mean(np.array([r['k99_exact'] for r in R])/np.array([r['opt_pg'] for r in R])):.3f}")

if __name__ == "__main__": main()
