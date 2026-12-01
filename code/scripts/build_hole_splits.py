
import sys, os, time; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from build_discvis import EXTRA
from pgagp.data.graph_dataset import GraphDataset
for sp in ["holes_tr", "holes_dv"]:
    t=time.time(); d = GraphDataset(sp, level=3, files=EXTRA[sp]); print(sp, len(d), "graphs", round(time.time()-t), "s", "hops" , d.graphs[0].hops is not None, "Tmax", max(g.T for g in d.graphs), flush=True)
