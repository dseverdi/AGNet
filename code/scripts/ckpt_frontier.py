"""Checkpoint frontier: exact greedy test evaluation of every saved checkpoint of one run.
For each ep*.pt (+ best.pt, last.pt) in --run: greedy decode on the test subset (sorted by name, every --stride-th,
core families rand/random/randsimple/simple/min, OPT_PG > 0), exact CGAL coverage, paper-1 reward.
Appends to $PGAGP_CACHE/eval/frontier_<run>_<split>.csv (ckpt, epoch, name, family, n, opt_pg, k, exact_cov, exact_reward);
checkpoints already present in the CSV are skipped, so the script can be re-run while training continues.
  python scripts/ckpt_frontier.py --run s1_pghops_seed44 --split test --stride 5 --procs 8"""
import sys, os, csv, glob, re, argparse, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.train.reward import reward as paper1_reward
CORE = {"rand", "random", "randsimple", "simple", "min"}
def exact_job(args):
    path, s = args; return VisibilityOracle(read_pol(path)).coverage(np.asarray(s)) if len(s) else 0.0
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--procs", type=int, default=8); a = ap.parse_args()
    rd = CACHE / "runs" / a.run; out = CACHE / "eval" / f"frontier_{a.run}_{a.split}.csv"
    done = {r["ckpt"] for r in csv.DictReader(open(out))} if out.exists() else set()
    cks = sorted(glob.glob(str(rd / "ep*.pt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0])) + [str(rd / "best.pt"), str(rd / "last.pt")]
    cks = [p for p in cks if os.path.exists(p)]
    ds = GraphDataset(a.split, level=3); sel = sorted(range(len(ds)), key=lambda j: ds[j].name)[::a.stride]
    sel = [j for j in sel if ds[j].opt_pg > 0 and ds[j].name.split("-")[0] in CORE]; gs_all = [ds[j] for j in sel]
    for ckp in cks:
        ck = torch.load(ckp, map_location="cuda", weights_only=False); ep = ck.get("epoch", -1); key = f"{os.path.basename(ckp)}@{ep}"
        if key in done: continue
        pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), remove=bool(ck.get("remove", False))).cuda(); pol.load_state_dict(ck["model"]); pol.eval(); recs, jobs = [], []
        for s in range(0, len(gs_all), 16):
            gs = gs_all[s:s + 16]; b = to_dev(collate(gs), "cuda"); ms = int(0.34 * max(g.T for g in gs)) + 2
            with torch.no_grad(): tg, pg, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=ms)
            tg, pg = tg.cpu().numpy(), pg.cpu().numpy()
            for i, g in enumerate(gs):
                m = tg[i] >= 0; xy = g.position_xy(); recs.append((g, int(m.sum()))); jobs.append((str(DATASET_PATH / a.split / (g.name + ".pol")), xy[tg[i][m], pg[i][m]].tolist()))
        with Pool(a.procs) as pool: ec = pool.map(exact_job, jobs, chunksize=4)
        rows = [dict(ckpt=key, epoch=ep, name=g.name, family=g.name.split("-")[0], n=g.n, opt_pg=g.opt_pg, k=k, exact_cov=round(float(c), 6),
                     exact_reward=round(float(paper1_reward(np.array([c]), np.array([k]), g.n)[0]), 6)) for (g, k), c in zip(recs, ec)]
        new = not out.exists()
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader() if new else None; w.writerows(rows)
        kk = np.mean([r["k"] / r["opt_pg"] for r in rows]); ge = np.mean([r["exact_cov"] >= 0.99 for r in rows])
        print(f"{os.path.basename(ckp)} epoch {ep}: k/OPT {kk:.3f}  >=0.99 {ge:.3f}  n={len(rows)}", flush=True)
