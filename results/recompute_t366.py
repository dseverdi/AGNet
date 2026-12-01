
import pandas as pd, numpy as np, json
def SD(v): return float(np.std(v, ddof=1))
E="/mnt/hdd/research/MLAG/pgagp/eval/"; core=set(json.load(open("/tmp/core_hashes.json"))); fams={"rand","random","randsimple","simple","min"}
p=pd.read_csv(E+"policy_s1_pghops_seed1234_test.csv"); H=dict(zip(p.file,p.hash))
def sub(df, s):
    df=df[df.fam.isin(fams)&(df.opt_pg>0)]
    return df if s=="T370" else df[df.name.map(lambda n: H.get(n) in core)]
def geo(tag): return pd.read_csv(E+f"geo_baselines_{tag}_test.csv")
def thr(tag): return pd.read_csv(E+f"geo_baselines_{tag}_test_thr.csv")
out={}
seeds=["s1_pghops_seed1234_e400","s1_pghops_seed11_e400","s1_pghops_seed22_e400","s1_pghops_seed33_e400","s1_pghops_seed44_e400"]
GSEEDS=["s1_pghops_seed1234_e400","s1_pghops_seed11_e400","s1_pghops_seed22_e400","s1_pghops_seed33_e400","s1_pghops_seed44_e400_best"]
seeds200=["s1_pghops_seed1234","s1_pghops_seed11","s1_pghops_seed22","s1_pghops_seed33","s1_pghops_seed44"]
for S in ("T370","T366"):
    o={}
    # Table 2 / Table 19 / 20 / Fig 4 / Table 8 from thr files (five 400-ep seeds) and geo files
    T=[sub(thr(t),S) for t in seeds]; o["N"]=len(T[0]); o["dropped"]=sorted(set(sub(thr(seeds[0]),"T370").name)-set(T[0].name)) if S=="T366" else []
    cuts=[("090","0.90"),("095","0.95"),("098","0.98"),("099","0.99"),("0995","0.995"),("100","1.00")]
    pc=pd.read_csv(E+"partial_cover_T370.csv"); pc=sub(pc,S).set_index("name"); kmap={"090":"k90","095":"k95","098":"k98","099":"k99","0995":"k995","100":"k100"}
    t19={}; t20={}; fig={}
    for c,lab in cuts:
        row={}; row20={}
        vals=[(t[f"policy_k_at_{c}"]/t.opt_pg).mean() for t in T]; row["policy"]=(np.mean(vals),SD(vals))
        ks=pc[kmap[c]].reindex(T[0].name).values
        rv=[(t[f"policy_k_at_{c}"].values/ks).mean() for t in T]; row20["policy"]=(np.mean(rv),SD(rv))
        row20["kstar"]=((ks/T[0].opt_pg.values).mean(), float(np.median(ks/T[0].opt_pg.values)), float((ks/T[0].opt_pg.values).max()))
        for m in ["hopfps","eucfps","reflex","random","untrained"]:
            row[m]=(T[0][f"{m}_k_at_{c}"]/T[0].opt_pg).mean(); row20[m]=(T[0][f"{m}_k_at_{c}"].values/ks).mean()
        t19[lab]=row; t20[lab]=row20
    o["t19"]=t19; o["t20"]=t20
    g=[sub(geo(t),S) for t in GSEEDS]; o["seed44_variants"]={v:(sub(geo("s1_pghops_seed44_e400_"+v),S).pipe(lambda x:(x.policy_k_at_099/x.opt_pg).mean())) for v in ["best","ep299","last"]}; o["seed44_thr"]=(T[4].policy_k_at_099/T[4].opt_pg).mean(); g200=[sub(geo(t),S) for t in seeds200]
    o["t2_400"]=[np.mean([(x.policy_k_at_099/x.opt_pg).mean() for x in g]),SD([(x.policy_k_at_099/x.opt_pg).mean() for x in g]),np.mean([(x.policy_k_at_100/x.opt_pg).mean() for x in g]),SD([(x.policy_k_at_100/x.opt_pg).mean() for x in g])]
    o["t2_400_per_seed"]=[(x.policy_k_at_099/x.opt_pg).mean() for x in g]
    o["t2_200"]=[np.mean([(x.policy_k_at_099/x.opt_pg).mean() for x in g200]),SD([(x.policy_k_at_099/x.opt_pg).mean() for x in g200]),np.mean([(x.policy_k_at_100/x.opt_pg).mean() for x in g200]),SD([(x.policy_k_at_100/x.opt_pg).mean() for x in g200])]
    o["fisk"]=(g[0].fisk_k/g[0].opt_pg).mean()
    o["below1_400"]=[float((x.policy_k_at_099<x.opt_pg).mean()) for x in g]; o["median_ratio_400"]=[float(np.median(x.policy_k_at_099/x.opt_pg)) for x in g]
    runs={}
    for tag in ["s1_pghops_seed1234","nodist_seed1234","nohop_seed1234","nodistnohop_seed1234","s1_pghops_tau1_seed1234","s1_pghops_tau999_seed1234","rho10_seed1234","rho1_seed1234","covstate_seed1234","covstate_seed11","covstate_seed22","covstate_tau999_seed1234","covstate_tau999_scaled_seed1234","reinforce_seed1234","s1_pghops_seed1234_e400","hopsonly_seed1234","hopsonly_seed11","s1_pghops_seed11","holes_ft_seed1234","holes_ft_seed11","holes_ft_seed22"]:
        x=sub(geo(tag),S); runs[tag]=[(x.policy_k_at_099/x.opt_pg).mean(),(x.policy_k_at_100/x.opt_pg).mean()]
    o["runs"]=runs
    x=g[0]; o["orderings"]={m:[(x[f"{m}_k_at_099"]/x.opt_pg).mean(),(x[f"{m}_k_at_100"]/x.opt_pg).mean()] for m in ["hopfps","reflex","eucfps","random","untrained"]}
    # Table 8 by family (five 400-ep seeds)
    fam={}
    for f in ["rand","random","randsimple","simple","min"]:
        xs=[x[x.fam==f] for x in g]; v99=[(x.policy_k_at_099/x.opt_pg).mean() for x in xs]; v100=[(x.policy_k_at_100/x.opt_pg).mean() for x in xs]
        fam[f]=dict(N=len(xs[0]),k99=(np.mean(v99),SD(v99)),hop=(xs[0].hopfps_k_at_099/xs[0].opt_pg).mean(),k100=(np.mean(v100),SD(v100)))
    o["t8"]=fam
    # Table 21 sliver
    sl=sub(pd.read_csv(E+"sliver_T370.csv"),S); t21={}
    for m in ["policy","random"]:
        s=sl[sl[f"{m}_n_unc"]>0]; t21[m]=dict(N=len(s),pct_reflex_mean=s[f"{m}_pct_reflex"].mean(),pct_reflex_median=float(s[f"{m}_pct_reflex"].median()),below05=float((s[f"{m}_pct_reflex"]<0.5).mean()),q10=s[f"{m}_frac_unc_q10_reflex"].mean(),pct_bnd=s[f"{m}_pct_bnd"].mean())
    o["t21"]=t21
    # fig data
    F=[]
    for c,lab in cuts:
        r=dict(t=float(lab),ilp_over_opt=t20[lab]["kstar"][0],policy_opt=t19[lab]["policy"][0],policy_opt_sd=t19[lab]["policy"][1],policy_ilp=t20[lab]["policy"][0],policy_ilp_sd=t20[lab]["policy"][1])
        for m in ["hopfps","eucfps","reflex","random","untrained"]: r[f"{m}_opt"]=t19[lab][m]; r[f"{m}_opt_sd"]=0.0; r[f"{m}_ilp"]=t20[lab][m]; r[f"{m}_ilp_sd"]=0.0
        F.append(r)
    pd.DataFrame(F).to_csv(E+f"fig_threshold_data_{S}.csv",index=False)
    out[S]=o
json.dump(out,open(E+"t366_recompute.json","w"),indent=1,default=float); print("ok", out["T366"]["N"], out["T366"]["dropped"])
