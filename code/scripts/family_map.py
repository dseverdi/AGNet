"""Map AGPIL families to AGPVG generator archives by content hash, and build a hash-deduplicated pool of
same-generator polygons (n 200-1000) absent from every AGPIL split.
Outputs (under $PGAGP_CACHE/tmp/): family_map.csv (AGPIL split, family, archive, count),
fresh_pool.csv (archive, n, hash, path; one row per unique hash), family_counts.csv (AGPIL split x family counts, OPT/n)."""
import sys, os, glob, tarfile, csv, collections
sys.path.insert(0, os.path.expanduser("~/Radno/MLAG/code/PGAGP"))
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.discvis import poly_hash
SRC = os.path.expanduser("~/Radno/MLAG/dataset/AGPVG"); OUT = "/mnt/hdd/research/MLAG/pgagp/tmp"; EX = OUT + "/agpvg_all"
os.makedirs(EX, exist_ok=True)
for t in sorted(glob.glob(SRC + "/*.tgz")):
    d = os.path.join(EX, os.path.basename(t)[:-4])
    if not os.path.isdir(d): tarfile.open(t).extractall(d)
# AGPIL side: hash -> (split, family, n, opt_pg)
agpil = {}
for s in ["train", "dev", "test", "large"]:
    for r in csv.DictReader(open(f"/mnt/hdd/research/MLAG/pgagp/agsol/labels_{s}.csv")):
        fam = os.path.basename(r["file"]).split("-")[0]
        agpil.setdefault(r["hash"], (s, fam, int(r["n"]), int(r["k_pg"]) if r["k_pg"] not in ("", "-1") else -1))
# AGPVG side: hash -> list of (archive, n, path)
vg = collections.defaultdict(list)
for f in glob.glob(EX + "/**/*.pol", recursive=True):
    try: P = read_pol(f)
    except Exception: continue
    arch = f[len(EX) + 1:].split("/")[0]; vg[poly_hash(P)].append((arch, P.n_total, f))
# family map: AGPIL (split, family) x archive
fm = collections.Counter(); unmatched = collections.Counter()
for h, (s, fam, n, _) in agpil.items():
    if h in vg:
        for arch in sorted({a for a, _, _ in vg[h]}): fm[(s, fam, arch)] += 1
    else: unmatched[(s, fam)] += 1
with open(OUT + "/family_map.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["split", "family", "archive", "count"])
    for (s, fam, arch), k in sorted(fm.items()): w.writerow([s, fam, arch, k])
    for (s, fam), k in sorted(unmatched.items()): w.writerow([s, fam, "UNMATCHED", k])
# family counts and OPT/n per AGPIL split
fc = collections.defaultdict(list)
for h, (s, fam, n, k) in agpil.items(): fc[(s, fam)].append((n, k))
with open(OUT + "/family_counts.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["split", "family", "count", "n_min", "n_max", "opt_over_n_mean"])
    for (s, fam), v in sorted(fc.items()):
        r = [k / n for n, k in v if k > 0]; w.writerow([s, fam, len(v), min(n for n, _ in v), max(n for n, _ in v), round(sum(r) / len(r), 4) if r else ""])
# fresh same-generator pool: unique hashes absent from AGPIL, n 200-1000
with open(OUT + "/fresh_pool.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["archives", "n", "hash", "path"])
    for h, lst in vg.items():
        if h in agpil: continue
        n = lst[0][1]
        if 200 <= n <= 1000: w.writerow(["|".join(sorted({a for a, _, _ in lst})), n, h, lst[0][2]])
print("AGPIL hashes", len(agpil), "AGPVG unique hashes", len(vg))
print("family map rows", len(fm), "unmatched groups", dict(unmatched))
