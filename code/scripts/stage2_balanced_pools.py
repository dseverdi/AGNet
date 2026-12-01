
import sys, os, glob, csv, collections; sys.path.insert(0, os.path.expanduser("~/Radno/MLAG/code/PGAGP"))
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.discvis import poly_hash
T = "/mnt/hdd/research/MLAG/pgagp/tmp"
known = set()
for s in ["train", "dev", "test", "large"]: known |= {r["hash"] for r in csv.DictReader(open(f"/mnt/hdd/research/MLAG/pgagp/agsol/labels_{s}.csv"))}
pool = collections.defaultdict(list); seen = set()
for r in csv.DictReader(open(T + "/fresh_pool.csv")):
    fam = os.path.basename(r["path"]).split("-")[0]
    if fam in ("rand", "randsimple", "randvon") and r["hash"] not in seen: pool[fam].append(r["path"]); seen.add(r["hash"])
for f in sorted(glob.glob("/mnt/hdd/projekti/archive/AGSol/final/instances/agp2009a-orthorand/*.pol")):
    P = read_pol(f); h = poly_hash(P)
    if h in known or h in seen or not (200 <= P.n_total <= 1000): continue
    pool["random"].append(f); seen.add(h)
tr, dv = [], []
for fam, L in sorted(pool.items()):
    L = sorted(L); dv += [f for i, f in enumerate(L) if i % 10 == 0]; tr += [f for i, f in enumerate(L) if i % 10 != 0]
open(T + "/s2bal_tr.txt", "w").write("\n".join(tr)); open(T + "/s2bal_dv.txt", "w").write("\n".join(dv))
print({k: len(v) for k, v in pool.items()}, "tr", len(tr), "dv", len(dv), collections.Counter(os.path.basename(f).split("-")[0] for f in dv))
