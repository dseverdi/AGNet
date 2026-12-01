# PGAGP — point-guard Art Gallery sampler

Follow-up to VGAGP (vertex guards). Question: can an RL policy place point guards anywhere in a
polygon from coordinates alone, with no visibility computation at inference?

Model: constrained Delaunay triangulation -> graph network over triangles -> pointer over triangles
-> point inside the chosen triangle -> repeat or stop. Training: PO/BT with the VGAGP reward from a
cached visibility grid. Evaluation: exact CGAL coverage, AGSol optima as reference.

Layout
  pgagp/geometry   polygon I/O (.pol with holes), CDT + dual graph, candidate grids
  pgagp/oracle     exact visibility (CGAL via skgeom), disc-vis cache
  pgagp/data       graph datasets / batching
  pgagp/model      encoder, decoder, position head
  pgagp/train      reward, PO/BT loss, training loop
  pgagp/eval       metrics, tables, structural tests
  tests/           verification scripts, one per module (plain python, assert-based)
  scripts/         CLI entry points

Environment: ~/.conda/envs/MLAG/bin/python (torch 2.4.1 + CUDA, skgeom, shapely, scipy, triangle).
Data: $DATASET_PATH (AGPIL splits); caches and labels under /mnt/hdd/research/MLAG/pgagp/.
Run tests: python tests/run_all.py

