#!/bin/bash
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp; export DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL
R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
echo start $(date)
for s in 11 22; do
  $PY -u scripts/stophead_train.py --init $R/s1_pghops_seed$s/best.pt --tag stophead_seed$s --epochs 8 > $R/stophead_seed$s.log 2>&1
  for i in 0 1 2 3; do DEV=cpu $PY -u scripts/stophead_sweep.py --ckpt $R/stophead_seed$s/best.pt --split test --shard $i/4 > $E/stophead_s${s}_test_shard$i.log 2>&1 & done; wait
  echo seed $s done $(date)
done
echo DONE $(date)
