#!/bin/bash
# Stage 2: fine-tune the main model on n 200-1000 (AGPVG holdout-free set) mixed with 400 original train polygons.
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "waiting for GPU $(date)"; while pgrep -f 'ckpt_tag hopsonly_seed1234' > /dev/null; do sleep 60; done
echo "fine-tuning $(date)"
$PY -u -m pgagp.train.po_bt --init $R/s1_pghops_seed1234/best.pt --split stage2_tr+train:400 --dev_split stage2_dv --epochs 30 --batch_size 32 --token_budget 1230000 --K 8 --pg_weight 1.0 --use_hops 1 --lr 5e-5 --eval_every 1 --ckpt_tag s2_ft_hops_seed1234 --seed 1234 > $R/s2_ft_hops_seed1234.log 2>&1
echo "exact evals $(date)"
for sp in large test; do $PY -u scripts/eval_policy.py --ckpt $R/s2_ft_hops_seed1234/best.pt --split $sp --K 4 --level 3 > $E/policy_s2_ft_hops_seed1234_$sp.log 2>&1; done
echo "DONE $(date)"
