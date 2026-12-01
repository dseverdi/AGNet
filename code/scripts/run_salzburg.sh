#!/bin/bash
# Out-of-generator evaluation: Salzburg-generator polygons (split 'salzburg'), labels, witness cache, oracle-cut evaluation of the five 400-epoch policies.
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp; export DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL
R=$PGAGP_CACHE/runs; E=$PGAGP_CACHE/eval
echo start $(date)
$PY -u scripts/label_agsol.py --splits salzburg --timeout 900 --procs 10 > $E/label_salzburg.log 2>&1
echo labels done $(date)
$PY -u scripts/build_discvis.py --splits salzburg --level 3 --M 1000 --procs 12 > $E/discvis_salzburg.log 2>&1
echo discvis done $(date)
$PY -c "from pgagp.data.graph_dataset import GraphDataset; ds=GraphDataset('salzburg', level=3); print(len(ds), sum(g.opt_pg>0 for g in ds))" > $E/graphs_salzburg.log 2>&1
echo graphs done $(date)
for s in 1234 11 22 33 44; do
  CK=$R/s1_pghops_seed${s}_e400/best.pt
  DEV=cpu $PY -u scripts/geo_baselines_thr.py --ckpt $CK --split salzburg --stride 1 > $E/geo_thr_salzburg_seed$s.log 2>&1 &
done
wait
for f in $E/geo_baselines_s1_pghops_seed*_e400_salzburg_thr.csv; do echo $f; done
CK=$R/s1_pghops_seed1234/best.pt
$PY -u scripts/eval_policy.py --ckpt $CK --split salzburg --K 16 --level 3 > $E/policy_s1_pghops_seed1234_salzburg.log 2>&1
DEV=cpu $PY -u scripts/stage5_split.py --ckpt $CK --split salzburg --stride 1 --core_only 0 --controls 1 --tag s1_pghops_seed1234 > $E/stage5_salzburg.log 2>&1
echo DONE $(date)
