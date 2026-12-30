"""Exact evaluation of a trained policy on a split: greedy decode and best-of-K sampling, exact CGAL coverage,
|S|/n, |S|/OPT_PG, |S|/OPT_VG(exact), H2 counts (|S| < OPT_VG), position-usage statistics.
  python scripts/eval_policy.py --ckpt /mnt/hdd/research/MLAG/pgagp/runs/<tag>/best.pt --split test [--K 16] [--limit 0]
Writes $PGAGP_CACHE/eval/policy_<tag>_<split>.csv and prints a summary (overall + per family)."""
import sys, os, glob, json, time, argparse, csv, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.config import DATASET_PATH, CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy, arch_kwargs
from pgagp.train.po_bt import vis_batch
def _vk(pol, gs):   # extra rollout kwargs for coverage-state (positive-control) policies
    if not getattr(pol, 'cov_state', False): return {}
    V, W = vis_batch(gs); return dict(vis=V, wmask=W, env_tau=2.0)
from pgagp.train.reward import batch_rewards
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.visibility import VisibilityOracle

def load_optvg(split):
    p = CACHE / "eval" / f"optvg_{split}.csv"
    return {r["hash"]: int(r["k_exact"]) for r in csv.DictReader(open(p)) if r["status"] == "optimal"} if p.exists() else {}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--level", type=int, default=3); ap.add_argument("--tau", type=float, default=0.99); ap.add_argument("--max_steps_frac", type=float, default=0.34); ap.add_argument("--stop_thr", type=float, default=0.5); ap.add_argument("--tag", default=""); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; ck = torch.load(a.ckpt, map_location=dev)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from build_discvis import EXTRA
    files = EXTRA.get(a.split)
    ds = GraphDataset(a.split, level=a.level, limit=a.limit, files=files) if files else GraphDataset(a.split, level=a.level, limit=a.limit)
    if a.limit and files: ds.graphs = ds.graphs[:a.limit]
    polpath = {os.path.basename(f)[:-4]: f for f in (files or [])}
    pol = PointGuardPolicy(P=ck["P"], **arch_kwargs(ck), use_hops=bool(ck.get("use_hops", False)), use_dist=bool(ck.get("use_dist", True)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False)), cov_scale=float(ck.get("cov_scale", 0.0)), ce=bool(ck.get("ce", False)), vertex_only=bool(ck.get("vertex_only", False))).to(dev)
    pol.load_state_dict(ck["model"]); pol.eval()
    if pol.ce: a.max_steps_frac = max(a.max_steps_frac, 0.45)   # ce policies stop via the stop head (threshold --stop_thr)
    optvg = load_optvg(a.split); tag = os.path.basename(os.path.dirname(a.ckpt)); rows = []; t0 = time.time()
    # size-adaptive batches: sort by triangle count, cap B*Tmax (encoder attention) and B*K*Tmax (decoder state)
    order = sorted(range(len(ds)), key=lambda j: ds[j].T); batches = []; cur = []
    for j in order:
        T = ds[j].T; B = len(cur) + 1
        if cur and (B * T > 12000 or B * a.K * T > 50000 or B > 64): batches.append(cur); cur = []
        cur.append(j)
    if cur: batches.append(cur)
    with torch.no_grad():
        for bi_, idxs in enumerate(batches):
            i = bi_ * 64
            gs = [ds[j] for j in idxs]; b = to_dev(collate(gs), dev); ms = int(a.max_steps_frac * max(g.T for g in gs)) + 2 + (max(g.holes for g in gs) // 3)
            tg, pg, _, kg = pol.rollout(b, K=1, greedy=True, max_steps=ms, stop_thr=a.stop_thr if pol.ce else None, **_vk(pol, gs))
            ts, ps, _, ks = pol.rollout(b, K=a.K, greedy=False, max_steps=ms, stop_thr=a.stop_thr if pol.ce else None, **_vk(pol, gs))
            Rs, Cs = batch_rewards(gs, ts, ps, a.K, tau=a.tau)                      # pick best-of-K by cache reward (what a user could do with the cache)
            for bi, g in enumerate(gs):
                O = VisibilityOracle(read_pol(polpath[g.name] if g.name in polpath else str(DATASET_PATH / a.split / (g.name + ".pol"))))
                def exact(t, p):
                    m = t >= 0; xy = g.position_xy()[t[m], p[m]]; return O.coverage(xy) if O is not None else float("nan"), int(m.sum()), (p[m] >= g.G).mean() if m.any() else 0.0
                cg, kg_, corner_g = exact(tg[bi].cpu().numpy(), pg[bi].cpu().numpy())
                kb = int(Rs[bi].argmax()); cb, kb_, corner_b = exact(ts[bi * a.K + kb].cpu().numpy(), ps[bi * a.K + kb].cpu().numpy())
                # position-head entropy proxy: how many distinct positions used across the K samples (per chosen triangle)
                pp = ps[bi * a.K:(bi + 1) * a.K].cpu().numpy(); tt = ts[bi * a.K:(bi + 1) * a.K].cpu().numpy(); msk = pp >= 0; pos_hist = np.bincount(pp[msk], minlength=g.P) / max(1, msk.sum())
                # conditional entropy H(position | triangle) over triangles chosen >= 3 times across the K samples (0 = deterministic position per triangle)
                cond = []
                for tri_id in np.unique(tt[msk]):
                    q = pp[msk][tt[msk] == tri_id]
                    if len(q) >= 3: h = np.bincount(q, minlength=g.P) / len(q); cond.append(float(-(h[h > 0] * np.log(h[h > 0])).sum()))
                pos_cond_entropy = float(np.mean(cond)) if cond else float("nan")
                rows.append(dict(file=g.name, hash=g.hash, n=g.n, T=g.T, opt_pg=g.opt_pg, opt_vg_exact=optvg.get(g.hash, -1), opt_vg_label=g.opt_vg,
                                 k_greedy=kg_, cov_greedy=round(cg, 6), corner_frac_greedy=round(float(corner_g), 3),
                                 k_bestK=kb_, cov_bestK=round(cb, 6), corner_frac_bestK=round(float(corner_b), 3), pos_entropy=round(float(-(pos_hist[pos_hist > 0] * np.log(pos_hist[pos_hist > 0])).sum()), 3), pos_cond_entropy=round(pos_cond_entropy, 3)))
            if bi_ % 10 == 0: print(f"{len(rows)}/{len(ds)} {time.time()-t0:.0f}s", flush=True)
    out = CACHE / "eval" / f"policy_{tag}_{a.split}.csv"
    with open(out, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    R = rows; n = len(R)
    def summ(sel, name):
        sel = [r for r in R if sel(r)]; m = len(sel)
        if m == 0: return
        lab = [r for r in sel if r["opt_pg"] > 0 and r["opt_vg_exact"] > 0]
        for mode in ("greedy", "bestK"):
            k = np.array([r[f"k_{mode}"] for r in sel]); cov = np.array([r[f"cov_{mode}"] for r in sel]); nn_ = np.array([r["n"] for r in sel])
            kl = np.array([r[f"k_{mode}"] for r in lab]); opg = np.array([r["opt_pg"] for r in lab]); ovg = np.array([r["opt_vg_exact"] for r in lab]); covl = np.array([r[f"cov_{mode}"] for r in lab]); ok = covl >= a.tau
            print(f"  {name:12s} {mode:6s} n={m:5d} cov {cov.mean():.4f} | >=0.99 {np.mean(cov>=0.99):.3f} >=0.95 {np.mean(cov>=0.95):.3f} | k/n {np.mean(k/nn_):.3f} | k/OPT_PG {np.mean(kl/opg):.3f} k/OPT_VG {np.mean(kl/ovg):.3f} "
                  f"| feasible(>=tau) & k<OPT_VG {np.mean(ok & (kl<ovg)):.3f} (of those with OPT_PG<OPT_VG: {np.mean((ok & (kl<ovg))[opg<ovg]) if (opg<ovg).any() else float('nan'):.3f}) | k==OPT_PG&feasible {np.mean(ok & (kl==opg)):.3f} | corner frac {np.mean([r[f'corner_frac_{mode}'] for r in sel]):.2f}")
    print(f"== {tag} on {a.split} ({n} polygons, {time.time()-t0:.0f}s) -> {out}"); summ(lambda r: True, "all")
    for fam in sorted({r["file"].split("-")[0] for r in R}): summ(lambda r, f=fam: r["file"].split("-")[0] == f, fam)
    print("  position entropy (nats; uniform over %d positions = %.2f): pooled %.3f, conditional on triangle %.3f" % (ck["P"], np.log(ck["P"]), float(np.mean([r["pos_entropy"] for r in R])), float(np.nanmean([r["pos_cond_entropy"] for r in R]))))
    lab = [r for r in R if r["opt_pg"] > 0 and r["opt_vg_exact"] > 0]
    for thr in (0.99, 0.999):
        for mode in ("greedy", "bestK"):
            k = np.array([r[f"k_{mode}"] for r in lab]); cv = np.array([r[f"cov_{mode}"] for r in lab]); ovg = np.array([r["opt_vg_exact"] for r in lab]); opg = np.array([r["opt_pg"] for r in lab]); ok = cv >= thr
            print(f"  H2 @cov>={thr}: {mode:6s} feasible {ok.mean():.3f} | feasible & k<OPT_VG {np.mean(ok & (k<ovg)):.3f} | feasible & k<=OPT_PG {np.mean(ok & (k<=opg)):.3f} | mean k/OPT_PG among feasible {np.mean((k/opg)[ok]) if ok.any() else float('nan'):.3f}")

if __name__ == "__main__": main()
