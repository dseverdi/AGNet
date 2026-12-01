#!/bin/bash
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp; export DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL
R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
COMMON="--epochs 200 --batch_size 32 --K 8 --level 3 --use_hops 1 --pg_weight 1.0 --eval_every 2 --save_every 10 --eval_bs 64"
echo start $(date)
for s in 11 22; do $PY -u -m pgagp.train.po_bt $COMMON --cov_state 1 --seed $s --ckpt_tag covstate_seed$s > $R/covstate_seed$s.log 2>&1 & done; wait
echo training done $(date)
for s in 11 22; do
  CK=$R/covstate_seed$s/best.pt
  $PY -u scripts/eval_policy.py --ckpt $CK --split test --K 16 --level 3 > $E/policy_covstate_seed${s}_test.log 2>&1
  DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $CK --split test --stride 5 > $E/geo_covstate_seed$s.log 2>&1 &
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $CK --split test --stride 5 --controls 0 --exclude_dups $E/test_dup_hashes.txt --tag covstate_seed$s > $E/stage5_covstate_seed$s.log 2>&1 &
done; wait
echo DONE $(date)
