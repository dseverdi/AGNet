"""Policy proposals for Stage 3 coupling: greedy decode + union of K sampled decodes, mapped to discvis cache rows.
  python scripts/policy_proposals.py --ckpt <best.pt> --split test [--K 16] [--stride 1]
Writes $PGAGP_CACHE/eval/proposals_<tag>_<split>.pkl: {hash: dict(name, n, greedy_rows, sample_rows, infer_secs)}.
infer_secs = batch wall time / batch size (GPU, amortised)."""
import sys, os, time, argparse, pickle, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.config import CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
def rows_of(g, t, p):
    m = t >= 0; t, p = t[m], p[m]; G = g.G
    return sorted(set(np.where(p < G, t * G + p, g.corner_rows[t, np.clip(p - G, 0, 2)]).tolist()))
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--K", type=int, default=16)
ap.add_argument("--level", type=int, default=3); ap.add_argument("--stride", type=int, default=1); ap.add_argument("--stop_thr", type=float, default=0.5); a = ap.parse_args()
dev = "cuda"; ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), ce=bool(ck.get("ce", False)), vertex_only=bool(ck.get("vertex_only", False))).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from build_discvis import EXTRA
files = EXTRA.get(a.split); ds = GraphDataset(a.split, level=a.level, files=files) if files else GraphDataset(a.split, level=a.level)
sel = sorted(range(len(ds)), key=lambda j: ds[j].name)[::a.stride]; order = sorted(sel, key=lambda j: ds[j].T); batches = []; cur = []
for j in order:
    T = ds[j].T; B = len(cur) + 1
    if cur and (B * T > 12000 or B * a.K * T > 50000 or B > 64): batches.append(cur); cur = []
    cur.append(j)
if cur: batches.append(cur)
out = {}; frac = 0.45 if pol.ce else 0.34; t0 = time.time()
with torch.no_grad():
    for idxs in batches:
        gs = [ds[j] for j in idxs]; b = to_dev(collate(gs), dev); ms = int(frac * max(g.T for g in gs)) + 2 + (max(g.holes for g in gs) // 3)
        torch.cuda.synchronize(); t1 = time.time()
        tg, pg, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=ms, stop_thr=a.stop_thr if pol.ce else None); torch.cuda.synchronize(); tg_secs = (time.time() - t1) / len(gs)
        ts, ps, _, _ = pol.rollout(b, K=a.K, greedy=False, max_steps=ms, stop_thr=a.stop_thr if pol.ce else None)
        tg, pg, ts, ps = tg.cpu().numpy(), pg.cpu().numpy(), ts.cpu().numpy(), ps.cpu().numpy()
        for bi, g in enumerate(gs):
            samp = set()
            for k in range(a.K): samp |= set(rows_of(g, ts[bi * a.K + k], ps[bi * a.K + k]))
            out[g.hash] = dict(name=g.name, n=g.n, holes=g.holes, T=g.T, opt_pg=g.opt_pg, greedy_rows=rows_of(g, tg[bi], pg[bi]), sample_rows=sorted(samp), infer_secs=tg_secs)
tag = os.path.basename(os.path.dirname(a.ckpt)); p = CACHE / "eval" / f"proposals_{tag}_{a.split}.pkl"; pickle.dump(out, open(p, "wb"))
print(f"{len(out)} polygons in {time.time()-t0:.0f}s -> {p}; mean |greedy| {np.mean([len(v['greedy_rows']) for v in out.values()]):.1f}, mean |union of {a.K}| {np.mean([len(v['sample_rows']) for v in out.values()]):.1f}")
