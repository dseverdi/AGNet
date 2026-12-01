
import pandas as pd, numpy as np, json, csv
E="/mnt/hdd/research/MLAG/pgagp/eval/"; core=set(json.load(open("/tmp/core_hashes.json"))); fams={"rand","random","randsimple","simple","min"}
P=pd.read_csv(E+"policy_s1_pghops_seed1234_test.csv"); H=dict(zip(P.file,P.hash))
optvg={r["hash"]:int(r["k_exact"]) for r in csv.DictReader(open(E+"optvg_test.csv")) if r["status"]=="optimal"}
def sub(df): df=df[df.fam.isin(fams)&(df.opt_pg>0)]; return df[df.name.map(lambda n: H.get(n) in core)]
def geo(tag): return sub(pd.read_csv(E+f"geo_baselines_{tag}_test.csv")).set_index("name")
pc=sub(pd.read_csv(E+"partial_cover_T370.csv")).set_index("name"); pcv=pd.read_csv(E+"partial_cover_T422_vertices.csv").set_index("name")
out={}
def SD(v): return float(np.std(v,ddof=1))
def mt(tags, col="k99", table=pc):
    v=[]; c=[]; f=[]
    for t in tags:
        g=geo(t); ks=table[col].reindex(g.index).values
        v.append(float((g.policy_k_at_099.values/ks).mean())); c.append(float((g.policy_k_at_099/g.opt_pg).mean())); f.append(float((g.policy_k_at_100/g.opt_pg).mean()))
    return dict(matched=(float(np.mean(v)),SD(v) if len(v)>1 else 0, v), cut=(float(np.mean(c)),SD(c) if len(c)>1 else 0), k100=(float(np.mean(f)),SD(f) if len(f)>1 else 0))
S400=["s1_pghops_seed1234_e400","s1_pghops_seed11_e400","s1_pghops_seed22_e400","s1_pghops_seed33_e400","s1_pghops_seed44_e400_best"]
S200=["s1_pghops_seed1234","s1_pghops_seed11","s1_pghops_seed22","s1_pghops_seed33","s1_pghops_seed44"]
out["m400"]=mt(S400); out["m200"]=mt(S200)
for t in ["s1_pghops_seed1234","s1_pghops_seed11","nodist_seed1234","nohop_seed1234","nodistnohop_seed1234","hopsonly_seed1234","hopsonly_seed11"]: out["m_"+t]=mt([t])
out["m_vg"]=mt(["vg_pghops_seed1234","vg_pghops_seed11","vg_pghops_seed22"], table=pcv)
out["m_vg_pointlattice"]=mt(["vg_pghops_seed1234","vg_pghops_seed11","vg_pghops_seed22"])
g=geo(S400[0]); ks=pc.k99.reindex(g.index).values
out["orderings_matched"]={m: float((g[f"{m}_k_at_099"].values/ks).mean()) for m in ["hopfps","reflex","eucfps","random","untrained"]}
out["orderings_cut"]={m: [float((g[f"{m}_k_at_099"]/g.opt_pg).mean()), float((g[f"{m}_k_at_100"]/g.opt_pg).mean())] for m in ["hopfps","reflex","eucfps","random","untrained"]}
out["fisk"]=[float((g.fisk_k/g.opt_pg).mean()), float((g.fisk_k.values/pc.k100.reindex(g.index).values).mean()), float(g.fisk_cov.min())]
out["fisk_vg"]=float((g.fisk_k/g.index.map(lambda n: optvg[H[n]])).mean())
# coverage sd at own stop for Table 4 rows, 1819 core
def own(tag):
    p=pd.read_csv(E+f"policy_{tag}_test.csv"); p=p[(p.opt_pg>0)&p.hash.isin(core)]; assert len(p)==1819, (tag,len(p))
    return dict(k=float((p.k_greedy/p.opt_pg).mean()), pas=float((p.cov_greedy>=0.99).mean()*100), sd=float(p.cov_greedy.std(ddof=1)), b985=float((p.cov_greedy<0.985).mean()*100), kin=float((p[p.n<=198].k_greedy/p[p.n<=198].opt_pg).mean()), kout=float((p[p.n>198].k_greedy/p[p.n>198].opt_pg).mean()), pin=float((p[p.n<=198].cov_greedy>=0.99).mean()*100), pout=float((p[p.n>198].cov_greedy>=0.99).mean()*100))
tags=["s1_pghops_seed1234","s1_pghops_seed11","s1_pghops_seed22","s1_pghops_seed33","s1_pghops_seed44","s1_pghops_seed1234_e400","s1_pghops_seed11_e400","s1_pghops_seed22_e400","s1_pghops_seed33_e400","s1_pghops_seed44_e400","s1_pghops_tau1_seed1234","s1_pghops_tau999_seed1234","rho10_seed1234","rho1_seed1234","covstate_seed1234","covstate_seed11","covstate_seed22","covstate_tau999_seed1234","covstate_tau999_scaled_seed1234","reinforce_seed1234","hopsrm_seed1234","nodist_seed1234","nohop_seed1234","nodistnohop_seed1234","hopsonly_seed1234","hopsonly_seed11","vg_pghops_seed1234","vg_pghops_seed11","vg_pghops_seed22"]
own_out={}
for t in tags:
    try: own_out[t]=own(t)
    except Exception as e: own_out[t]=str(e)
out["own"]=own_out
# large split
gl=pd.read_csv(E+"geo_baselines_s1_pghops_seed1234_large.csv"); gl=gl[(gl.opt_pg>0)&gl.fam.isin(fams)]; out["large_N"]=len(gl)
out["large"]={m: float((gl[f"{m}_k_at_099"]/gl.opt_pg).mean()) for m in ["policy","hopfps","reflex","eucfps","random","untrained"]}
out["large_k100"]={m: float((gl[f"{m}_k_at_100"]/gl.opt_pg).mean()) for m in ["policy","hopfps"]}
pl=pd.read_csv(E+"policy_s1_pghops_seed1234_large.csv"); pl=pl[pl.opt_pg>0]; pl=pl[pl.file.map(lambda f: any(f.split("/")[-1].startswith(x) for x in ["rand","random","randsimple","simple","min"]))]
out["large_own"]=dict(N=len(pl), k=float((pl.k_greedy/pl.opt_pg).mean()), cov=float(pl.cov_greedy.mean()), pas=float((pl.cov_greedy>=0.99).mean()*100))
# below OPT share, reflex
out["below1_400"]=[float((geo(t).policy_k_at_099<geo(t).opt_pg).mean()) for t in S400]
json.dump(out, open("/tmp/restructure_data.json","w"), indent=1, default=float)
print(json.dumps({k:v for k,v in out.items() if k!="own"}, default=float)[:3000])
print({k:(round(v["k"],3),round(v["pas"],1),round(v["sd"],4)) if isinstance(v,dict) else v for k,v in own_out.items()})
