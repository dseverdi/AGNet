#!/bin/bash
# Revision jobs for reviewer 2, started by hand inside tmux:  bash ~/Radno/MLAG/code/PGAGP/scripts/run_revision_jobs.sh
#  1. stop head on the frozen state of each capacity variant: training (8 epochs, GPU), then the exact sweep on the
#     test split in 4 CPU processes; same commands as scripts/run_stophead.sh used for the main model
#  2. learned baselines on T366 in 6 processes (scripts/run_learned_baselines.sh)
set -u
export HOME=/home/dseverdi PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/dseverdi/.conda/envs/MLAG/bin/python; R=$PGAGP_CACHE/runs; E=$PGAGP_CACHE/eval
cd /home/dseverdi/Radno/MLAG/code/PGAGP
{
echo "start $(date)"
for v in L8 A2h8 A0 L3; do
  t=stophead_cap_$v
  if [ -e $R/$t ]; then echo "$R/$t exists, skipping $v"; continue; fi
  $PY -u scripts/stophead_train.py --init $R/cap_${v}_seed1234/best.pt --tag $t --epochs 8 > $R/$t.log 2>&1; echo "train $t rc=$? $(date)"
  for i in 0 1 2 3; do DEV=cpu $PY -u scripts/stophead_sweep.py --ckpt $R/$t/best.pt --split test --shard $i/4 > $E/${t}_test_shard$i.log 2>&1 & done
  wait; echo "sweep $t done $(date)"
done
echo "stop heads DONE $(date)"
bash scripts/run_learned_baselines.sh 6
echo "ALL DONE $(date)"
} 2>&1 | tee $R/revision_jobs_driver.log
