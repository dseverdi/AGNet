#!/bin/bash
# Vertex-restricted arm, completion: seed 22 (same settings as run_vertex_arm.sh) + exact-coverage pipeline (stage5) for all three seeds.
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp
echo "start $(date)"
# stage5 for the two finished seeds (CPU) in parallel with training
for s in 1234 11; do
  t=vg_pghops_seed$s
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/$t/best.pt --split test --stride 5 --controls 0 --exclude_dups $E/test_dup_hashes.txt --tag $t > $E/stage5_$t.log 2>&1 &
done
s=22; t=vg_pghops_seed$s
$PY -u -m pgagp.train.po_bt --epochs 200 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --use_hops 1 --vertex_only 1 --ckpt_tag $t --seed $s --eval_every 2 > $R/$t.log 2>&1
echo "train done $(date)"
$PY -u scripts/eval_policy.py --ckpt $R/$t/best.pt --split test --K 16 --level 3 > $E/policy_${t}_test.log 2>&1
DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $R/$t/best.pt --split test --stride 5 > $E/geo_${t}.log 2>&1
DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/$t/best.pt --split test --stride 5 --controls 0 --exclude_dups $E/test_dup_hashes.txt --tag $t > $E/stage5_$t.log 2>&1
wait
echo "DONE $(date)"
