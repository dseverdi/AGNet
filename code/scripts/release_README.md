# AGP-PGVG: paired exact point-guard and vertex-guard optima

Exact optimal guard sets for the Art Gallery Problem on two benchmark collections:

- **AGPIL** (train / dev / test / large): simple polygons from the AGPIL learning benchmark.
- **AGP2013** hole families gB-simple-simple, gD-ortho-ortho and gD-simple-simple (polygons with holes).

For every polygon there are two optima:

- **OPT_PG**: guards anywhere in the polygon (point guards).
- **OPT_VG**: guards on polygon vertices.

Polygons are identified by file name and by a content hash (16 hex digits, invariant to file name). Polygon files are not redistributed here; use the original benchmark files.

## Files

- `manifest_<split>.csv` has one row per polygon file:
  - `split`, `file`, `hash`, `family`, `n` (vertices including holes), `holes`.
  - `k_pg`, `pg_status`, `pg_cov`, `pg_secs`: point-guard optimum (−1 if unsolved), status, exact coverage of the stored solution, and solve time in seconds (blank if not re-timed).
  - `pg_uncovered`, `vg_uncovered`: uncovered area fraction of the stored solution, as measured by our oracle (blank where not audited). This is not an exact certificate. AGSol solutions, which cover exactly, measure up to 6e-8 here, because rounding their rational guard coordinates (often at degenerate positions) to doubles opens slivers. Values below about 1e-7 are within the oracle's resolution.
  - `k_vg`, `vg_status`: exact vertex-guard optimum.
  - `k_vg_paper1`, `paper1_ref_optimal`: the vertex-guard reference value used in our earlier vertex-guard paper (the `.solution` files in the AGPIL folders, produced by our own earlier solver; they are not part of the AGPVG distribution) and whether it equals the certified optimum.
  - `pg_lt_vg`: 1 if point guards strictly beat vertex guards.
  - `k_published`: the published AGP2013 optimum, where available.
  - `generator_archive`: the AGPVG generator archive(s) that contain the same polygon.
  - `dup_same_split`, `dup_other_splits`: duplicates by content hash.
- `point_guard/<split>/<hash>.sol` stores the optimal point guards as one line `k x1 y1 … xk yk`. Coordinates are exact rationals `p/q` (AGSol output format).
- `vertex_guard/<split>/<hash>.vsol` stores the optimal vertex guards as one line `k i1 … ik`. The indices are 0-based into the concatenated vertex list (outer ring, then holes in file order).
- `summary.json` holds per-split counts; `SHA256SUMS` holds file checksums.

## How the labels were computed

- **Point guards:** AGSol (Tozoni, de Rezende, de Souza; ACM TOMS Algorithm 966), with the GLPK back-end and a Gurobi back-end for instances GLPK could not finish.
- **Vertex guards:** an iterative witness ILP over all polygon vertices, solved with HiGHS. Each round solves the ILP, computes the exact uncovered region and adds witness points in every uncovered piece larger than 1e-12 of the polygon area, until none remains.
  - Certificate: the final witness ILP optimum is a lower bound on OPT_VG, since any cover of the polygon covers every witness. The returned set is an upper bound when it covers the polygon. `vg_status = optimal` means both hold: the ILP was solved to optimality and the stored set measures zero uncovered area.
  - `vg_status = optimal_within_resolution` means the stored set leaves only slivers below the oracle's resolution (see `vg_uncovered`). The value is then a proven lower bound and very likely, but not certainly, optimal.
  - A looser 1e-7 threshold, used in an earlier version, let real slivers through on about 3% of polygons.
  - Each ILP is solved with presolve on and off and the smaller cover is kept. HiGHS presolve was observed to return a suboptimal cover with a zero-gap optimality certificate.
- **Verification:** every stored guard set was re-checked with an independent visibility oracle. Visibility polygons are computed exactly (CGAL triangular-expansion visibility, exact predicates and constructions). Their union and area are evaluated in double precision. Only sets with covered-area fraction ≥ 1 − 1e-6 are released; all released sets reach 1.000000 to six decimals. AGSol's own optimality certificate is exact.
- **External check:** for gD-ortho-ortho and gD-simple-simple, `k_pg` is compared with the published AGP2013 optimum, matched by instance name. The single disagreement (gD-simple `250:1000v-100h_9`: 113 here, 112 published) was re-solved from scratch with the Gurobi back-end and again gives 113. The published value probably refers to a different version of the instance. The published gB list uses different instance names (hole groups 20/70/120 vs 25/75/125 in the instance files) and cannot be aligned, so gB has no `k_published`.
- **Internal check:** an independent iterative witness ILP over a dense candidate set (triangulation lattice plus vertices) never finds fewer guards than AGSol on the 1,250 instances where it converged. One apparent exception (AGPIL test `randvon-500-20`: 37 vs 38) left three uncovered slivers totalling 1.1e-7 of the area. At a tighter tolerance the ILP needs 38 guards, and a fresh AGSol/Gurobi solve also returns 38.

## Known caveats

- A few AGPIL polygons have no point-guard optimum. They are tiny integer polygons on which the solver crashed, plus a small number of timeouts; see `pg_status`.
- The vertex-guard reference values used in our earlier paper are not all optimal: 836 of 12,404 (6.7%) exceed the certified optimum, and none is below it.
  - By family: `min` 94/97 (1.43× the optimum on average), `rand` 716/10,671, `random` 16/304, `randvon` 10/778; `randsimple`, `simple`, `fat` and `vonkoch` have none.
  - Use `k_vg`, not `k_vg_paper1`.
- Two vertex optima (train `randsimple-40-2`, `randsimple-60-24`) hit the ILP iteration cap with a persistent sliver. They are certified by the earlier reference sets, which have the ILP lower-bound size and cover the polygon; the stored `.vsol` is that set.
- Some polygons appear in more than one AGPIL split (`dup_other_splits`). Remove them from evaluation splits if train/test independence matters.
- AGP2013 timeouts are left unsolved. gD-simple-simple is partial: the 2000- and 5000-vertex instances are beyond reach within our time limits.
- AGPIL families come from different generator archives (AGPVG tarballs and the AGP2009a instance folders). The table below is generated from content-hash matches. agp2008a-orthorand and agp2008b-orthorand are identical, so their polygons list both. `UNMATCHED` means no archive contains the polygon.
