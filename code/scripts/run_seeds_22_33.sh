#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 22 33; do $PY -u -m pgagp.train.po_bt --epochs 200 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --use_hops 1 --ckpt_tag s1_pghops_seed$s --seed $s --eval_every 2 > $R/s1_pghops_seed$s.log 2>&1 & done
wait
for s in 22 33; do
  $PY scripts/redundancy_diag.py --ckpt $R/s1_pghops_seed$s/best.pt 2>/dev/null > $E/diag_s1_pghops_seed${s}_final.json
  $PY -u scripts/eval_policy.py --ckpt $R/s1_pghops_seed$s/best.pt --split test --K 4 --level 3 > $E/policy_s1_pghops_seed${s}_test.log 2>&1
done
echo DONE
