"""Build the disc-vis cache for whole dataset splits in parallel. Usage:
  python scripts/build_discvis.py --splits train dev test large probe --level 3 --M 1000 --procs 22
Writes a manifest CSV per split to $PGAGP_CACHE/discvis/manifest_<split>.csv (file, hash, n, holes, n_tris, n_cand, secs)."""
import sys, os, glob, time, argparse, csv; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from pgagp.config import DATASET_PATH, CACHE
from pgagp.geometry.polygon import read_pol
from pgagp.oracle.discvis import build, poly_hash

EXTRA = {"tvrdja": ["/mnt/hdd/research/MLAG/osijek/tvrdja/tvrdja_s4.pol", "/mnt/hdd/research/MLAG/osijek/tvrdja/tvrdja_s1.pol"],
         "agp2013_gB": sorted(glob.glob("/mnt/hdd/projekti/archive/AGSol/final/instances/gB-simple-simple/*.pol")),
         "agp2013_gDortho": sorted(glob.glob("/mnt/hdd/projekti/archive/AGSol/final/instances/gD-ortho-ortho/*.pol")),
         "agp2013_gDsimple": sorted(glob.glob("/mnt/hdd/research/MLAG/osijek/agp2013/gD-simple-simple/*.pol"))}

def _stride_split(files, k=5):   # same rule as stage5_split: sort by polygon name, every k-th is evaluation
    names = sorted(os.path.basename(f)[:-4] for f in files); ev = set(names[::k])
    return [f for f in files if os.path.basename(f)[:-4] not in ev], [f for f in files if os.path.basename(f)[:-4] in ev]
_tr, _dv = [], []
for _k in ("agp2013_gB", "agp2013_gDortho"):
    a_, b_ = _stride_split(EXTRA[_k]); _tr += a_; _dv += b_
EXTRA["holes_tr"], EXTRA["holes_dv"] = sorted(_tr), sorted(_dv)   # 480 train / 120 held-out (the Stage 5 evaluation polygons)

_s2 = "/mnt/hdd/research/MLAG/pgagp/tmp/stage2_candidates.txt"   # AGPVG polygons n 200-1000 absent from every AGPIL split (content hash)
if os.path.exists(_s2): EXTRA["stage2_agpvg"] = sorted(l.split(",")[0] for l in open(_s2) if l.strip())
if "stage2_agpvg" in EXTRA:   # fixed 90/10 holdout for checkpoint selection (every 10th file in sorted order -> dev)
    EXTRA["stage2_tr"] = [f for i, f in enumerate(EXTRA["stage2_agpvg"]) if i % 10 != 0]; EXTRA["stage2_dv"] = [f for i, f in enumerate(EXTRA["stage2_agpvg"]) if i % 10 == 0]
_g = sorted(glob.glob("/mnt/hdd/research/MLAG/pgagp/tmp/stage2_gen/*.pol"))   # Stage 2 v2: generated ortho/simple + non-von-Koch AGPVG
for _k in ["s2bal_tr", "s2bal_dv"]:   # Stage 2 family-balanced: same-generator fresh pools (rand, random, randsimple, randvon), 10% holdout per family
    _p = f"/mnt/hdd/research/MLAG/pgagp/tmp/{_k}.txt"
    if os.path.exists(_p): EXTRA[_k] = [l.strip() for l in open(_p) if l.strip()]
if "stage2_agpvg" in EXTRA and _g:
    _v2 = sorted([f for f in EXTRA["stage2_agpvg"] if "rvk" not in f] + _g)
    EXTRA["stage2v2_all"] = _v2; EXTRA["stage2v2_tr"] = [f for i, f in enumerate(_v2) if i % 10 != 0]; EXTRA["stage2v2_dv"] = [f for i, f in enumerate(_v2) if i % 10 == 0]

def one(args):
    f, level, M, seed = args; t = time.time()
    try:
        P = read_pol(f); d = build(P, level=level, M=M, seed=seed)
        return (f, poly_hash(P), P.n_total, len(P.holes), int(d["n_tris"]), len(d["cand_xy"]), round(time.time() - t, 2), "")
    except Exception as e:
        return (f, "", -1, -1, -1, -1, round(time.time() - t, 2), repr(e)[:200])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["test", "dev", "train"]); ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--M", type=int, default=1000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--procs", type=int, default=22); a = ap.parse_args()
    for split in a.splits:
        files = EXTRA.get(split) or sorted(glob.glob(str(DATASET_PATH / split / "*.pol")))
        t0 = time.time(); rows = []
        with Pool(a.procs) as pool:
            for i, row in enumerate(pool.imap_unordered(one, [(f, a.level, a.M, a.seed) for f in files], chunksize=4)):
                rows.append(row)
                if i % 500 == 0: print(f"[{split}] {i}/{len(files)} {time.time()-t0:.0f}s", flush=True)
        out = CACHE / "discvis" / f"manifest_{split}_L{a.level}_M{a.M}_s{a.seed}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["file", "hash", "n", "holes", "n_tris", "n_cand", "secs", "error"]); w.writerows(sorted(rows))
        bad = [r for r in rows if r[-1]]
        print(f"[{split}] done {len(files)} polygons in {time.time()-t0:.0f}s, errors {len(bad)}, mean cand {sum(r[5] for r in rows if not r[-1])/max(1,len(rows)-len(bad)):.0f} -> {out}", flush=True)
        for r in bad[:10]: print("  ERR", r[0], r[-1])
