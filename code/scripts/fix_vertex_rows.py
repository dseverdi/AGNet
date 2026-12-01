"""Recompute the VERTEX rows of every disc-vis cache file (bug: vertex queries from 1e-9-rounded coordinates)."""
import sys, os, glob, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from pgagp.config import CACHE
from pgagp.oracle.visibility import VisibilityOracle
from pgagp.geometry.polygon import read_pol
import csv
def one(args):
    npz, polfile = args
    try:
        z = np.load(npz); d = {k: z[k] for k in z.files}; P = read_pol(polfile); O = VisibilityOracle(P)
        vis = np.unpackbits(d["vis_packed"], axis=1, count=int(d["M"])).astype(bool); vrows = np.flatnonzero(d["cand_tri"] < 0)
        W = d["witnesses"]; changed = 0
        for i in vrows:
            new = O.sees(*d["cand_xy"][i], W); changed += int((new != vis[i]).any()); vis[i] = new
        d["vis_packed"] = np.packbits(vis, axis=1); np.savez_compressed(npz, **d); return (npz, len(vrows), changed, "")
    except Exception as e: return (npz, -1, -1, repr(e)[:200])
if __name__ == "__main__":
    # map hash -> pol file from the manifests
    h2f = {}
    for m in glob.glob(str(CACHE / "discvis" / "manifest_*_L3_M1000_s0.csv")):
        for r in csv.DictReader(open(m)):
            if r["hash"]: h2f[r["hash"]] = r["file"]
    files = sorted(glob.glob(str(CACHE / "discvis" / "L3_M1000_s0_v" / "*.npz"))); jobs = [(f, h2f[os.path.basename(f)[:-4]]) for f in files if os.path.basename(f)[:-4] in h2f]
    print(len(files), "cache files,", len(jobs), "with known polygon", flush=True); t0 = time.time(); tot = ch = 0; bad = []
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        for i, (f, nv, c_, err) in enumerate(pool.imap_unordered(one, jobs, chunksize=8)):
            if err: bad.append((f, err))
            else: tot += nv; ch += c_
            if i % 1000 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
    print(f"done: vertex rows {tot}, changed {ch} ({ch/max(1,tot):.1%}), errors {len(bad)} {bad[:3]}", flush=True)
