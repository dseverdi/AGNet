
import sys, os, json, torch; sys.path.insert(0, os.path.expanduser("~/Radno/MLAG/code/PGAGP"))
from pgagp.data.graph_dataset import GraphDataset
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import evaluate, evaluate_fixedcov, GROUP
ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False))).cuda(); pol.load_state_dict(ck["model"])
ds = GraphDataset(sys.argv[2], level=3)
for g in ds.graphs: g.grp = GROUP.get(g.name.split("-")[0], g.name.split("-")[0])
r = evaluate(pol, ds, "cuda", tau=0.99, lam=1.0, rho=3.0); r.update(evaluate_fixedcov(pol, ds, "cuda"))
print(json.dumps({"ckpt": sys.argv[1], "split": sys.argv[2], **r}))
