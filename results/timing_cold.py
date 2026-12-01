
import sys, os, time, json, numpy as np, torch, shapely
CODE=os.path.expanduser("~/Radno/MLAG/code/PGAGP"); sys.path.insert(0, CODE); sys.path.insert(0, CODE+"/scripts"); os.chdir(CODE)
from stage5_split import Vis, reverse_delete, vis_stop, CORE, _vk
from pgagp.config import DATASET_PATH
from pgagp.data.graph_dataset import GraphDataset, collate, build_graph
from pgagp.model.policy import PointGuardPolicy
from pgagp.train.po_bt import to_dev
from pgagp.geometry.polygon import read_pol
from pgagp.geometry.triangulate import triangulate, candidates
from pgagp.oracle.discvis import build, greedy, poly_hash
from pgagp.oracle.visibility import VisibilityOracle
from geo_baselines import rows_of
E="/mnt/hdd/research/MLAG/pgagp/eval/"; R="/mnt/hdd/research/MLAG/pgagp/runs/"
ck=torch.load(R+"s1_pghops_seed1234/best.pt", map_location="cpu", weights_only=False)
pol=PointGuardPolicy(P=ck["P"], use_hops=bool(ck.get("use_hops",False)), use_dist=bool(ck.get("use_dist",True))).to("cpu"); pol.load_state_dict(ck["model"]); pol.eval()
excl=set(open(E+"test_dup_hashes.txt").read().split())
ds=GraphDataset("test", level=3); sel=sorted(range(len(ds)), key=lambda j: ds[j].name)[::5]
sel=[j for j in sel if ds[j].opt_pg>0 and ds[j].name.split("-")[0] in CORE]
STEP=int(sys.argv[1]) if len(sys.argv)>1 else 6
rows=[]; kept=0
def witness_mask(O, vp, W):
    return shapely.contains_xy(vp, W[:,0], W[:,1]) | shapely.intersects_xy(vp.boundary.buffer(1e-7*O.scale), W[:,0], W[:,1])
with torch.no_grad():
    g=ds[sel[0]]; pol.rollout(to_dev(collate([g]),"cpu"), K=1, greedy=True, max_steps=g.T, no_eos=True)   # warm-up
for j in sel:
    g=ds[j]; path=str(DATASET_PATH/"test"/(g.name+".pol")); P=read_pol(path); h=poly_hash(P)
    if h in excl: continue
    kept+=1
    if (kept-1) % STEP: continue
    o=dict(name=g.name, n=int(g.n), T=int(g.T), opt=int(g.opt_pg))
    t=time.time(); O=VisibilityOracle(P); o["t_oracle"]=time.time()-t
    t=time.time(); tg=triangulate(P); cxy,ctri,cb=candidates(tg,3); o["t_tri"]=time.time()-t
    d=build(P, level=3, M=1000, seed=0); xy=d["cand_xy"]; W=d["witnesses"]; Vc=g.vis_all(); o["ncand"]=int(len(xy))
    # ---------- greedy with visibility, cold ----------
    vg=Vis(O, xy); t=time.time()
    Vn=np.stack([witness_mask(O, vg(r), W) for r in range(len(xy))]).astype(bool); o["g_t_V_cand"]=time.time()-t
    o["V_agree"]=float((Vn==Vc).mean())
    t=time.time(); cols=[]
    for w in W:
        vp=O.visibility_polygon(w[0], w[1]); cols.append(witness_mask(O, vp, xy) if vp is not None else np.zeros(len(xy),bool))
    o["g_t_V_wit"]=time.time()-t
    t=time.time(); seq=greedy(Vc, target=1.0); o["g_t_order"]=time.time()-t
    t=time.time(); ch,_=vis_stop(vg, seq, O, xy, Vc, 0.99); o["g_t_cut99"]=time.time()-t
    t=time.time(); rm=reverse_delete(vg, ch, O); o["g_t_rm99"]=time.time()-t; o["g_k99"]=len(rm)
    vg2=Vis(O, xy); vg2.m=dict(vg.m)
    t=time.time(); ch,_=vis_stop(vg2, seq, O, xy, Vc, 1.0); o["g_t_cut100"]=time.time()-t
    t=time.time(); rm=reverse_delete(vg2, ch, O); o["g_t_rm100"]=time.time()-t; o["g_k100"]=len(rm)
    # ---------- policy, single query, cold ----------
    try:
        t=time.time(); build_graph(path, 3, 1000, 0, "test"); o["p_t_graph"]=time.time()-t
    except Exception as e: o["p_t_graph"]=None; o["graph_err"]=str(e)[:80]
    b=to_dev(collate([g]),"cpu")
    with torch.no_grad():
        t=time.time(); tf,pf,_,_=pol.rollout(b, K=1, greedy=True, max_steps=g.T, no_eos=True); o["p_t_infer"]=time.time()-t
    seqp=rows_of(g, tf[0].cpu().numpy(), pf[0].cpu().numpy())
    vp_=Vis(O, xy); t=time.time(); ch,_=vis_stop(vp_, seqp, O, xy, Vc, 0.99); o["p_t_cut99"]=time.time()-t; o["p_nvis99"]=len(vp_.m)
    t=time.time(); rm=reverse_delete(vp_, ch, O); o["p_t_rm99"]=time.time()-t; o["p_k99"]=len(rm)
    vp2=Vis(O, xy); t=time.time(); ch,_=vis_stop(vp2, seqp, O, xy, Vc, 1.0); o["p_t_cut100"]=time.time()-t; o["p_nvis100"]=len(vp2.m)
    t=time.time(); rm=reverse_delete(vp2, ch, O); o["p_t_rm100"]=time.time()-t; o["p_k100"]=len(rm)
    rows.append(o); json.dump(rows, open("/tmp/timing_rows.json","w")); print(len(rows), g.name, round(o["g_t_V_cand"],2), round(o["g_t_V_wit"],2), flush=True)
print("DONE", len(rows), "threads", torch.get_num_threads(), flush=True)
