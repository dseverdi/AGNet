"""Where does the last percent lie? For each T370 polygon: cut the placement order at 99% witness coverage, take the
uncovered witnesses, and rank each one's distance to the nearest reflex vertex (and to the boundary) among all M witnesses
of the same polygon. Percentile 0.5 = no association; low = uncovered area is near reflex corners / boundary.
Orders: 400-epoch seed-1234 policy (greedy, no EOS) and a random triangle order (centroid position). Output: eval/sliver_T370.csv"""
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.getcwd())
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.discvis import build
from pgagp.config import DATASET_PATH
sys.path.insert(0, "scripts"); from geo_baselines_thr import rows_of, reflex_points, CEN
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(os.environ["CK"], map_location=dev)
pol = PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops", False)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False)), cov_scale=float(ck.get("cov_scale", 0.0)), vertex_only=bool(ck.get("vertex_only", False))).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
ds = GraphDataset("test", level=3); sel = sorted(range(len(ds)), key=lambda j: ds[j].name)[::5]; sel = [j for j in sel if ds[j].opt_pg > 0]
CORE = {"rand", "random", "randsimple", "simple", "min"}
def seg_dist(pts, a, b):
    ab = b - a; t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-18), 0, 1); proj = a + t[:, None] * ab; return np.linalg.norm(pts - proj, axis=1)
def boundary_dist(P, pts):
    d = np.full(len(pts), np.inf)
    for ring in P.rings:
        ring = np.asarray(ring, float)
        for i in range(len(ring)): d = np.minimum(d, seg_dist(pts, ring[i - 1], ring[i]))
    return d
def pct(vals_sub, vals_all):   # mean percentile rank of the subset within the full set
    order = np.sort(vals_all); return float(np.mean(np.searchsorted(order, vals_sub, side="right") / len(order)))
rows = []
with torch.no_grad():
    for j in sel:
        g = ds[j]; fam = g.name.split("-")[0]
        if fam not in CORE: continue
        P = read_pol(str(DATASET_PATH / "test" / f"{g.name}.pol")); d = build(P, level=3, M=1000, seed=0)
        W = d["witnesses"]; V = g.vis_all(); assert V.shape[1] == len(W)
        R = reflex_points(P); 
        if len(R) == 0: continue
        dref_all = np.sqrt(((W[:, None, :] - R[None, :, :]) ** 2).sum(-1)).min(1); dbnd_all = boundary_dist(P, W)
        b = to_dev(collate([g]), dev)
        tf, pf, _, _ = pol.rollout(b, K=1, greedy=True, max_steps=g.T, no_eos=True); seq_pol = rows_of(g, tf[0].cpu().numpy(), pf[0].cpu().numpy())
        rng = np.random.default_rng(1234 + j); seq_rnd = [int(t * g.G + CEN) for t in rng.permutation(g.T)]
        out = dict(name=g.name, n=g.n, T=g.T, opt_pg=g.opt_pg, fam=fam, n_reflex=len(R), M=len(W))
        for tag, seq in [("policy", seq_pol), ("random", seq_rnd)]:
            covd = np.zeros(V.shape[1], bool); k = 0
            for r in seq:
                covd |= V[r]; k += 1
                if covd.mean() >= 0.99 - 1e-12: break
            unc = ~covd
            out[f"{tag}_k99"] = k; out[f"{tag}_n_unc"] = int(unc.sum())
            if unc.sum() == 0: out[f"{tag}_pct_reflex"] = np.nan; out[f"{tag}_pct_bnd"] = np.nan; out[f"{tag}_frac_unc_q10_reflex"] = np.nan; continue
            out[f"{tag}_pct_reflex"] = pct(dref_all[unc], dref_all); out[f"{tag}_pct_bnd"] = pct(dbnd_all[unc], dbnd_all)
            q10 = np.quantile(dref_all, 0.10); out[f"{tag}_frac_unc_q10_reflex"] = float((dref_all[unc] <= q10).mean())   # share of uncovered witnesses in the nearest-10% band around reflex vertices
            # also: the last percent BEFORE the cut for full coverage: witnesses never covered by the first k99 guards is 'unc'; nothing else needed
        rows.append(out)
        if len(rows) % 50 == 0: print(len(rows), flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(os.environ["PGAGP_CACHE"], "eval", "sliver_T370.csv"), index=False)
print(len(df)); print(df[[c for c in df.columns if "pct" in c or "frac" in c]].describe().loc[["mean", "50%"]].round(3).to_string())
