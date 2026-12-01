"""Best-of-K curve with an independent selector. Per polygon: greedy decode + 16 sampled decodes of the policy.
Each candidate set is scored (a) on the witness cache (the training-time reward) and (b) exactly with CGAL
(exact coverage, paper-1 reward). For K in {1,2,4,8,16} (first K samples; K=1 = greedy) the best set is chosen
by (a) or by (b) and evaluated EXACTLY. Output: $PGAGP_CACHE/eval/kcurve_<tag>_<split>.csv (per polygon, per K, per selector)
  python scripts/k_curve.py --ckpt <best.pt> --split test --stride 5 --procs 8"""
import sys, os, csv, argparse, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.train.reward import reward as paper1_reward
def exact_job(args):
    path, sets = args; P = read_pol(path); O = VisibilityOracle(P)
    return [O.coverage(np.asarray(s)) if len(s) else 0.0 for s in sets]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--K", type=int, default=16); a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False); pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), use_dist=bool(ck.get("use_dist", True)), vertex_only=bool(ck.get("vertex_only", False))).cuda(); pol.load_state_dict(ck["model"]); pol.eval()
    ds = GraphDataset(a.split, level=3); sel = sorted(range(len(ds)), key=lambda j: ds[j].name)[::a.stride]; sel = [j for j in sel if ds[j].opt_pg > 0]
    torch.manual_seed(0); recs = []; jobs = []
    for s in range(0, len(sel), 16):
        gs = [ds[j] for j in sel[s:s + 16]]; b = to_dev(collate(gs), "cuda"); ms = int(0.34 * max(g.T for g in gs)) + 2
        with torch.no_grad():
            tg, pg, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=ms); ts, ps, _, _ = pol.rollout(b, K=a.K, greedy=False, max_steps=ms)
        tg, pg, ts, ps = tg.cpu().numpy(), pg.cpu().numpy(), ts.cpu().numpy(), ps.cpu().numpy()
        for i, g in enumerate(gs):
            xy = g.position_xy(); V = g.vis(); cands = [(tg[i], pg[i])] + [(ts[i * a.K + k], ps[i * a.K + k]) for k in range(a.K)]
            sets, wcov, ks = [], [], []
            for t, p in cands:
                m = t >= 0; sets.append(xy[t[m], p[m]].tolist()); ks.append(int(m.sum())); wcov.append(float(V[t[m], p[m]].any(0).mean()) if m.any() else 0.0)
            recs.append(dict(name=g.name, n=g.n, opt_pg=g.opt_pg, k=ks, wcov=wcov)); jobs.append((str(DATASET_PATH / a.split / (g.name + ".pol")), sets))
    with Pool(a.procs) as pool: ecovs = pool.map(exact_job, jobs, chunksize=4)
    rows = []
    for r, ec in zip(recs, ecovs):
        k = np.array(r["k"]); wc = np.array(r["wcov"]); ec = np.array(ec)
        Rw = paper1_reward(wc, k, r["n"]); Re = paper1_reward(ec, k, r["n"])
        for K in [1, 2, 4, 8, 16]:
            idx = [0] if K == 1 else list(range(1, K + 1))   # K=1: greedy; K>1: first K samples
            for selname, R in [("cache", Rw), ("exact", Re)]:
                j = idx[int(np.argmax(R[idx]))]
                rows.append(dict(name=r["name"], n=r["n"], opt_pg=r["opt_pg"], K=K, selector=selname, k=int(k[j]), exact_cov=float(ec[j]), exact_reward=float(Re[j])))
    tag = os.path.basename(os.path.dirname(a.ckpt)); p = CACHE / "eval" / f"kcurve_{tag}_{a.split}.csv"
    with open(p, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("done", len(recs), "polygons ->", p)
