
import sys, os, json, torch; sys.path.insert(0, os.path.expanduser("~/Radno/MLAG/code/PGAGP"))
from pgagp.data.graph_dataset import GraphDataset
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import evaluate
ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False))).cuda(); pol.load_state_dict(ck["model"])
ds = GraphDataset("stage2_dv", level=3); r = evaluate(pol, ds, "cuda", batch_size=16, tau=0.99, lam=1.0, rho=3.0)
print(json.dumps({"ckpt": sys.argv[1], **{"dev_" + k: v for k, v in r.items()}}))
