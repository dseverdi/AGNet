#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# (1) convergence test: continue seed 44 from epoch 199 to 399 in a separate run dir, checkpoints every 10 epochs
$PY -u -m pgagp.train.po_bt --epochs 400 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --use_hops 1 --ckpt_tag s1_pghops_seed44_e400 --seed 44 --eval_every 2 --save_every 10 --resume $R/s1_pghops_seed44/last.pt > $R/s1_pghops_seed44_e400.log 2>&1 &
# (2) second hops-only seed (no per-step credit)
$PY -u -m pgagp.train.po_bt --epochs 200 --batch_size 32 --K 8 --level 3 --pg_weight 0.0 --use_hops 1 --ckpt_tag hopsonly_seed11 --seed 11 --eval_every 2 > $R/hopsonly_seed11.log 2>&1 &
wait
$PY -u scripts/ckpt_frontier.py --run s1_pghops_seed44_e400 --split test --stride 5 --procs 12 > $E/frontier_s1_pghops_seed44_e400.log 2>&1
$PY scripts/redundancy_diag.py --ckpt $R/hopsonly_seed11/best.pt 2>/dev/null > $E/diag_hopsonly_seed11_final.json
$PY -u scripts/eval_policy.py --ckpt $R/hopsonly_seed11/best.pt --split test --K 16 --level 3 > $E/policy_hopsonly_seed11_test.log 2>&1
DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $R/hopsonly_seed11/best.pt --split test --stride 5 > $E/geo_hopsonly_seed11.log 2>&1
echo DONE
