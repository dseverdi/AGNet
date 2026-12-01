#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { s=$1; $PY -u -m pgagp.train.po_bt --epochs 400 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --use_hops 1 --ckpt_tag s1_pghops_seed${s}_e400 --seed $s --eval_every 2 --save_every 10 --resume $R/s1_pghops_seed${s}/last.pt > $R/s1_pghops_seed${s}_e400.log 2>&1; }
run 1234 & run 22 & wait
run 11 & run 33 & wait
for s in 1234 22 11 33; do
  $PY -u scripts/eval_policy.py --ckpt $R/s1_pghops_seed${s}_e400/best.pt --split test --K 16 --level 3 > $E/policy_s1_pghops_seed${s}_e400_test.log 2>&1
  DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $R/s1_pghops_seed${s}_e400/best.pt --split test --stride 5 > $E/geo_s1_pghops_seed${s}_e400.log 2>&1
  $PY -u scripts/ckpt_frontier.py --run s1_pghops_seed${s}_e400 --split test --stride 5 --procs 8 > $E/frontier_s1_pghops_seed${s}_e400.log 2>&1
done
echo DONE
