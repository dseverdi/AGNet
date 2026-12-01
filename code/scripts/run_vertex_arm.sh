#!/bin/bash
# Vertex-restricted arm (C(P) = vertices): everything as the main policy except --vertex_only 1. Seeds 1234 and 11, 200 epochs.
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp
for s in 1234 11; do
  $PY -u -m pgagp.train.po_bt --epochs 200 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --use_hops 1 --vertex_only 1 --ckpt_tag vg_pghops_seed$s --seed $s --eval_every 2 > $R/vg_pghops_seed$s.log 2>&1 &
done
wait
for s in 1234 11; do
  t=vg_pghops_seed$s
  $PY -u scripts/eval_policy.py --ckpt $R/$t/best.pt --split test --K 16 --level 3 > $E/policy_${t}_test.log 2>&1
  DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $R/$t/best.pt --split test --stride 5 > $E/geo_${t}.log 2>&1
done
echo DONE
