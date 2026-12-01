"""Fixed-coverage comparison of any checkpoint (ce or plain) on a split: guards needed to reach witness coverage 1.0
(oracle stop on the cache), native stop (EOS for plain), head stop at several thresholds (ce). One JSON line."""
import sys, os, json, argparse, numpy as np, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.data.graph_dataset import GraphDataset
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import evaluate_ce
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--split", default="dev"); ap.add_argument("--level", type=int, default=3); ap.add_argument("--cap_frac", type=float, default=0.45); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
dev = "cuda"; ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), ce=bool(ck.get("ce", False)), vertex_only=bool(ck.get("vertex_only", False))).to(dev); pol.load_state_dict(ck["model"])
ds = GraphDataset(a.split, level=a.level, limit=a.limit)
res = dict(ckpt=a.ckpt, epoch=ck.get("epoch"), split=a.split); res.update(evaluate_ce(pol, ds, dev, cap_frac=a.cap_frac, no_eos=not pol.ce))
if not pol.ce:
    nat = evaluate_ce(pol, ds, dev, cap_frac=a.cap_frac, no_eos=False); res["native_guards_over_n"] = nat["native_guards_over_n"]; res["native_cov"] = nat["native_cov"]
print(json.dumps(res))
