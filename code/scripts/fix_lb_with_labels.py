import csv, numpy as np, shutil
from shapely.ops import unary_union
from pgagp.geometry.polygon import read_pol, read_solution_vertex
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.oracle.discvis import poly_hash
E = "/mnt/hdd/research/MLAG/pgagp/eval/"; C = "/mnt/hdd/research/MLAG/pgagp/"
rows = list(csv.DictReader(open(E + "optvg_train.csv"))); fields = list(rows[0].keys()); aud = []
for nm in ["randsimple-40-2", "randsimple-60-24"]:
    f = "/home/dseverdi/Radno/MLAG/dataset/AGPIL/train/" + nm; P = read_pol(f + ".pol"); O = VisibilityOracle(P); h = poly_hash(P); S = sorted(int(i) for i in read_solution_vertex(f + ".solution"))
    D = O.S.difference(unary_union([p for p in (O.visibility_polygon(x, y) for x, y in P.all_points()[np.asarray(S)]) if p is not None])); u = D.area / O.area
    assert u < 1e-12
    shutil.copyfile(C + f"optvg/train/{h}.vsol", C + f"optvg/train/{h}.vsol.lb"); open(C + f"optvg/train/{h}.vsol", "w").write(f"{len(S)} " + " ".join(map(str, S)) + "\n")
    for r in rows:
        if r["hash"] == h: assert int(r["k_exact"]) == len(S); r["status"] = "optimal"; r["cov"] = "1.0"
    aud.append(dict(split="train", file=f + ".pol", hash=h, n=P.n_total, k=len(S), uncovered_frac=u, n_parts=0 if D.is_empty else len(getattr(D, "geoms", [D])), largest_part=u))
with open(E + "optvg_train.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
with open(E + "vg_audit_v3fix.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(aud[0])); w.writeheader(); w.writerows(aud)
print(aud)
