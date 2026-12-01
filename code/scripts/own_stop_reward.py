"""Witness-coverage curve of the learned order around the policy's own stop (reviewer check on the break-even).
For each polygon (same selection as geo_baselines.py: test split, sorted by name, every 5th, with a point-guard optimum):
  seq_nat : greedy rollout with the end-of-sequence action (own stop, k_own guards)
  seq_full: greedy rollout with the end-of-sequence action masked (T guards)
Writes one JSON line per polygon with n, T, M (witnesses), k_own, whether seq_nat is a prefix of seq_full,
and the witness coverage after every prefix of both sequences.
  DEV=cpu python scripts/own_stop_reward.py --ckpt <best.pt> --split test --stride 5"""
import sys, os, json, argparse, time, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.config import CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
def rows_of(g, t, p):
    G = g.G; return [int(t_ * G + p_) if p_ < G else int(g.corner_rows[t_, p_ - G]) for t_, p_ in zip(t, p) if t_ >= 0]
def curve(V, seq):
    covd = np.zeros(V.shape[1], bool); out = []
    for r in seq: covd |= V[r]; out.append(int(covd.sum()))
    return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--stride", type=int, default=5); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    dev = os.environ.get("DEV", "cpu"); ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), use_dist=bool(ck.get("use_dist", True)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False)), cov_scale=float(ck.get("cov_scale", 0.0)), vertex_only=bool(ck.get("vertex_only", False))).to(dev)
    pol.load_state_dict(ck["model"]); pol.eval()
    assert not getattr(pol, "cov_state", False)
    ds = GraphDataset(a.split, level=3); sel = sorted(range(len(ds)), key=lambda j: ds[j].name)[::a.stride]; sel = [j for j in sel if ds[j].opt_pg > 0]
    if a.limit: sel = sel[:a.limit]
    tag = os.path.basename(os.path.dirname(a.ckpt)); p = CACHE / "eval" / f"own_stop_curve_{tag}_{a.split}.jsonl"; t0 = time.time()
    with open(p, "w") as fh:
        for ii, j in enumerate(sel):
            g = ds[j]; V = g.vis_all(); b = to_dev(collate([g]), dev)
            with torch.no_grad():
                tn, pn, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=int(0.34 * g.T) + 2); seq_nat = rows_of(g, tn[0].cpu().numpy(), pn[0].cpu().numpy())
                tf, pf, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=g.T, no_eos=True); seq_full = rows_of(g, tf[0].cpu().numpy(), pf[0].cpu().numpy())
            fh.write(json.dumps(dict(name=g.name, n=int(g.n), T=int(g.T), M=int(V.shape[1]), opt_pg=int(g.opt_pg), k_own=len(seq_nat), cap=int(0.34 * g.T) + 2,
                                     prefix_ok=bool(seq_nat == seq_full[:len(seq_nat)]), cov_nat=curve(V, seq_nat), cov_full=curve(V, seq_full))) + "\n")
            if ii % 50 == 0: print(f"{ii}/{len(sel)} {time.time()-t0:.0f}s", flush=True)
    print("done", len(sel), "->", p)
