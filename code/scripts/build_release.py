"""Build the paired point-/vertex-guard label release for AGPIL (train/dev/test/large) and the AGP2013 hole families.
  python scripts/build_release.py --procs 12 [--version v1]
Output under $PGAGP_CACHE/release/agp_pgvg_<version>/:
  manifest_<split>.csv            one row per polygon file (labels, verification, duplicates, generator archive)
  point_guard/<split>/<hash>.sol  AGSol optimum: "k x1 y1 ... xk yk" with exact rationals "p/q"
  vertex_guard/<split>/<hash>.vsol exact vertex optimum: "k i1 ... ik" (0-based indices into outer ring + holes)
  summary.json, README.md, SHA256SUMS; tarball agp_pgvg_<version>.tgz next to the folder."""
import sys, os, glob, csv, json, shutil, hashlib, tarfile, collections, argparse, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO)
from multiprocessing import Pool
from pgagp.config import CACHE
from pgagp.geometry.polygon import read_pol, read_agsol_sol
from pgagp.oracle.discvis import poly_hash
from pgagp.oracle.visibility import VisibilityOracle
sys.path.insert(0, os.path.join(REPO, "scripts")); from build_discvis import EXTRA

AGPIL = ["train", "dev", "test", "large"]
HOLES = {"agp2013_gB": "gB-simple-simple", "agp2013_gDortho": "gD-ortho-ortho", "agp2013_gDsimple": "gD-simple-simple"}
AGPVG_EX = "/mnt/hdd/research/MLAG/pgagp/tmp/agpvg_all"; AGSOL_INST = "/mnt/hdd/projekti/archive/AGSol/final/instances"
PUBLISHED = os.path.expanduser("~/Radno/MLAG/osijek/agp2013_holes_opt.csv")
TOL = 1e-6

def rd(p): return list(csv.DictReader(open(p, newline=""))) if os.path.exists(p) else []

def hash_one(f):
    try: P = read_pol(f); return f, poly_hash(P), P.n_total
    except Exception: return f, "", -1

def verify_one(args):
    f, sol = args; P = read_pol(f); h = poly_hash(P)
    if not os.path.exists(sol): return f, h, P.n_total, len(P.holes), -1, -1.0
    G = read_agsol_sol(sol); return f, h, P.n_total, len(P.holes), len(G), round(VisibilityOracle(P).coverage(G), 6)

def agpvg_index(procs):
    """hash -> sorted set of AGPVG generator archives containing that polygon (cached in tmp/agpvg_hash_index.csv)."""
    cache = "/mnt/hdd/research/MLAG/pgagp/tmp/generator_hash_index.csv"
    if not os.path.exists(cache):
        files = sorted(glob.glob(AGPVG_EX + "/**/*.pol", recursive=True)) + sorted(glob.glob(AGSOL_INST + "/agp2009a-*/**/*.pol", recursive=True))
        with Pool(procs) as pool: rows = pool.map(hash_one, files, chunksize=64)
        with open(cache, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["archive", "hash", "n", "path"])
            for f, h, n in rows:
                root = AGPVG_EX if f.startswith(AGPVG_EX) else AGSOL_INST
                if h: w.writerow([f[len(root) + 1:].split("/")[0], h, n, f])
    idx = collections.defaultdict(set)
    for r in rd(cache): idx[r["hash"]].add(r["archive"])
    return idx

def rel_file(f):
    for key in ("/AGPIL/", "/instances/", "/agp2013/"):
        if key in f: return ("AGPIL/" if key == "/AGPIL/" else "AGP2013/") + f.split(key, 1)[1]
    return os.path.basename(f)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=12); ap.add_argument("--version", default="v1"); a = ap.parse_args()
    t0 = time.time(); REL = CACHE / "release" / f"agp_pgvg_{a.version}"
    if REL.exists(): shutil.rmtree(REL)
    REL.mkdir(parents=True)
    gen = agpvg_index(a.procs); print(f"agpvg index {len(gen)} hashes {time.time()-t0:.0f}s", flush=True)
    pub = {r["instance"]: float(r["opt_pg"]) for r in rd(PUBLISHED) if r.get("opt_pg") not in (None, "")}
    manifests, summary = {}, {}
    # ---- AGPIL splits: AGSol point-guard labels + exact vertex optimum + original AGPIL vertex label
    for s in AGPIL:
        vg = {r["file"]: r for r in rd(CACHE / "eval" / f"optvg_{s}.csv")}; rows = []
        for r in rd(CACHE / "agsol" / f"labels_{s}.csv"):
            v = vg.get(r["file"], {}); pg_ok = r["status"] in ("ok", "cached") and float(r["cov"]) >= 1 - TOL
            vg_ok = v.get("status") in ("optimal", "max_iter", "notconverged") and int(v.get("k_exact", -1)) > 0   # classified by the audit below
            kl = int(v.get("k_label", -1)) if v else -1; kv = int(v["k_exact"]) if vg_ok else -1; kp = int(r["k_pg"]) if pg_ok else -1
            rows.append(dict(split=s, file=rel_file(r["file"]), hash=r["hash"], family=os.path.basename(r["file"]).split("-")[0], n=int(r["n"]), holes=int(r["holes"]),
                             k_pg=kp, pg_status="optimal" if pg_ok else r["status"], pg_cov=float(r["cov"]) if pg_ok else "", pg_secs=float(r["secs"]) if r["status"] == "ok" else "",
                             k_vg=kv, vg_status="optimal" if vg_ok else (v.get("status") or "missing"), k_vg_agpil_label=kl,
                             agpil_label_optimal=(int(kl == kv) if (kl > 0 and kv > 0) else ""), pg_lt_vg=(int(kp < kv) if (kp > 0 and kv > 0) else ""),
                             k_published="", generator_archive="|".join(sorted(gen.get(r["hash"], []))) or "UNMATCHED"))
        manifests[s] = rows
    # ---- hole families: AGSol labels (gDsimple has no manifest yet -> verify sols directly), vertex optimum from Stage-3 vertex ILP
    for s, fam in HOLES.items():
        lab = rd(CACHE / "agsol" / f"labels_{s}.csv")
        if not lab:
            with Pool(a.procs) as pool: res = pool.map(verify_one, [(f, str(CACHE / "agsol" / s / f"{poly_hash(read_pol(f))}.sol")) for f in EXTRA[s]], chunksize=1)
            lab = [dict(file=f, hash=h, n=n, holes=nh, k_pg=k, secs="", status=("cached" if k > 0 else "unsolved"), cov=c) for f, h, n, nh, k, c in res]
        st3 = {r["hash"]: r for r in rd(CACHE / "eval" / f"stage3_{s}_hops.csv")}; ovg = {r["hash"]: r for r in rd(CACHE / "eval" / f"optvg_{s}.csv")}; rows = []
        for r in lab:
            pg_ok = r["status"] in ("ok", "cached") and float(r["cov"]) >= 1 - TOL; kp = int(r["k_pg"]) if pg_ok else -1
            if r["hash"] in ovg:                 # dedicated exact OPT_VG run (tight tolerance, .vsol available)
                o = ovg[r["hash"]]; vg_ok = o["status"] in ("optimal", "max_iter", "notconverged") and int(o["k_exact"]) > 0; v = {"ilp_vert_status": o["status"]}; kv = int(o["k_exact"]) if vg_ok else -1
            else:                                # fallback: Stage-3 vertex ILP (k only)
                v = st3.get(r["hash"], {}); vg_ok = v.get("ilp_vert_status") == "optimal" and float(v.get("ilp_vert_cov") or -1) >= 1 - TOL
                kv = int(float(v["ilp_vert_k"])) if vg_ok else -1
            name = os.path.basename(r["file"])[:-4]
            rows.append(dict(split=s, file=rel_file(r["file"]), hash=r["hash"], family=fam, n=int(r["n"]), holes=int(r["holes"]),
                             k_pg=kp, pg_status="optimal" if pg_ok else r["status"], pg_cov=float(r["cov"]) if pg_ok else "", pg_secs=float(r["secs"]) if r["status"] == "ok" else "",
                             k_vg=kv, vg_status="optimal" if vg_ok else ("not_computed" if not v else v.get("ilp_vert_status")), k_vg_agpil_label=-1, agpil_label_optimal="",
                             pg_lt_vg=(int(kp < kv) if (kp > 0 and kv > 0) else ""), k_published=(int(pub[name]) if (name in pub and s != "agp2013_gB") else ""), generator_archive=fam))
        manifests[s] = rows
    # ---- audited uncovered-area fractions (double-precision union of exact visibility polygons), if available
    aud = {}
    for kind, pat in (("pg", "pg_audit*.csv"), ("vg", "vg_audit_v3*.csv")):
        for fn in sorted(glob.glob(str(CACHE / "eval" / pat))):
            for r in rd(fn): aud[(kind, r["split"], r["hash"])] = r["uncovered_frac"]
    for s, rows in manifests.items():
        for r in rows:
            r["pg_uncovered"] = aud.get(("pg", s, r["hash"]), "") if r["k_pg"] > 0 else ""; r["vg_uncovered"] = aud.get(("vg", s, r["hash"]), "") if r["k_vg"] > 0 else ""
            if r["k_vg"] > 0 and r["vg_uncovered"] != "":   # ILP optimum = lower bound; stored set = upper bound if it covers
                u = float(r["vg_uncovered"]); r["vg_status"] = "optimal" if u <= 1e-12 else ("optimal_within_resolution" if u <= 1e-7 else "lower_bound")
            elif r["k_vg"] > 0 and r["vg_status"] != "optimal": r["vg_status"] = "lower_bound"
            if r["vg_status"] == "lower_bound": r["agpil_label_optimal"] = ""; r["pg_lt_vg"] = ""
    # ---- duplicates by content hash across every split
    where = collections.defaultdict(list)
    for s, rows in manifests.items():
        for r in rows: where[r["hash"]].append(s)
    for s, rows in manifests.items():
        for r in rows:
            c = collections.Counter(where[r["hash"]]); r["dup_same_split"] = c[s] - 1; r["dup_other_splits"] = "|".join(sorted(k for k in c if k != s))
    # ---- write manifests + solution files
    cols = ["split", "file", "hash", "family", "n", "holes", "k_pg", "pg_status", "pg_cov", "pg_uncovered", "pg_secs", "k_vg", "vg_status", "vg_uncovered", "k_vg_agpil_label", "agpil_label_optimal",
            "pg_lt_vg", "k_published", "generator_archive", "dup_same_split", "dup_other_splits"]
    for s, rows in manifests.items():
        rows.sort(key=lambda r: r["file"])
        with open(REL / f"manifest_{s}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
        for r in rows:
            if r["k_pg"] > 0:
                d = REL / "point_guard" / s; d.mkdir(parents=True, exist_ok=True); shutil.copyfile(CACHE / "agsol" / s / f"{r['hash']}.sol", d / f"{r['hash']}.sol")
            src = CACHE / "optvg" / s / f"{r['hash']}.vsol"
            if r["k_vg"] > 0 and src.exists():
                d = REL / "vertex_guard" / s; d.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, d / f"{r['hash']}.vsol")
        pg = [r for r in rows if r["k_pg"] > 0]; vgr = [r for r in rows if r["k_vg"] > 0]; both = [r for r in rows if r["k_pg"] > 0 and r["k_vg"] > 0 and r["vg_status"] != "lower_bound"]
        lab = [r for r in rows if r["agpil_label_optimal"] != ""]; pb = [r for r in pg if r["k_published"] != ""]
        summary[s] = dict(files=len(rows), unique_hashes=len({r["hash"] for r in rows}), pg_optimal=len(pg), pg_status=dict(collections.Counter(r["pg_status"] for r in rows)),
                          vg_optimal=sum(r["vg_status"] == "optimal" for r in rows), vg_status=dict(collections.Counter(r["vg_status"] for r in rows)), pg_lt_vg=sum(r["pg_lt_vg"] == 1 for r in both), mean_pg_over_vg=round(sum(r["k_pg"] / r["k_vg"] for r in both) / len(both), 4) if both else None,
                          agpil_labels_checked=len(lab), agpil_labels_nonoptimal=sum(r["agpil_label_optimal"] == 0 for r in lab),
                          published_compared=len(pb), published_agree=sum(r["k_pg"] == r["k_published"] for r in pb),
                          dup_other_splits=sum(bool(r["dup_other_splits"]) for r in rows), n_range=[min(r["n"] for r in rows), max(r["n"] for r in rows)])
        print(s, json.dumps(summary[s]), flush=True)
    json.dump(summary, open(REL / "summary.json", "w"), indent=1)
    tab = ["", "## Counts (generated)", "", "| split | files | unique | n range | OPT_PG | OPT_VG | OPT_PG < OPT_VG | mean OPT_PG/OPT_VG | AGPIL labels non-optimal | agrees with published |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s, d in summary.items():
        tab.append(f"| {s} | {d['files']} | {d['unique_hashes']} | {d['n_range'][0]}–{d['n_range'][1]} | {d['pg_optimal']} | {d['vg_optimal']} | {d['pg_lt_vg']} | "
                   f"{d['mean_pg_over_vg'] if d['mean_pg_over_vg'] is not None else '–'} | "
                   f"{str(d['agpil_labels_nonoptimal']) + ' / ' + str(d['agpil_labels_checked']) if d['agpil_labels_checked'] else '–'} | "
                   f"{str(d['published_agree']) + ' / ' + str(d['published_compared']) if d['published_compared'] else '–'} |")
    fg = collections.Counter((r["family"], arch) for s in AGPIL for r in manifests[s] for arch in r["generator_archive"].split("|"))
    tab += ["", "## AGPIL family → generator archive (polygon counts over all AGPIL splits; generated)", "", "| family | archive | polygons |", "|---|---|---|"]
    tab += [f"| {f} | {g} | {k} |" for (f, g), k in sorted(fg.items())]
    summary["family_generator"] = {f"{f}|{g}": k for (f, g), k in sorted(fg.items())}; json.dump(summary, open(REL / "summary.json", "w"), indent=1)
    open(REL / "README.md", "w").write(open(os.path.join(REPO, "scripts", "release_README.md")).read().rstrip() + "\n" + "\n".join(tab) + "\n")
    with open(REL / "SHA256SUMS", "w") as fh:
        for p in sorted(REL.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS": fh.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(REL)}\n")
    with tarfile.open(str(REL) + ".tgz", "w:gz") as t: t.add(REL, arcname=REL.name)
    print(f"done {time.time()-t0:.0f}s -> {REL}.tgz", flush=True)

if __name__ == "__main__": main()
