#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -u -m pgagp.train.po_bt --epochs 200 --batch_size 32 --K 8 --level 3 --pg_weight 0.0 --use_hops 1 --ckpt_tag hopsonly_seed1234 --seed 1234 --eval_every 2 > $R/hopsonly_seed1234.log 2>&1 &
$PY -u -m pgagp.train.po_bt --epochs 200 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --use_hops 1 --ckpt_tag s1_pghops_seed11 --seed 11 --eval_every 2 > $R/s1_pghops_seed11.log 2>&1 &
wait
for t in hopsonly_seed1234 s1_pghops_seed11; do
  $PY scripts/redundancy_diag.py --ckpt $R/$t/best.pt 2>/dev/null > $E/diag_${t}_final.json
  $PY -u scripts/eval_policy.py --ckpt $R/$t/best.pt --split test --K 16 --level 3 > $E/policy_${t}_test.log 2>&1
done
echo DONE
