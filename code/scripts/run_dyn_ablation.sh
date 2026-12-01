#!/bin/bash
# Dynamic-feature ablation: which per-triangle distance feature carries the placement. Seed 1234, 200 epochs, main configuration otherwise.
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp; export DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL
R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
COMMON="--epochs 200 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --eval_every 2 --save_every 10 --eval_bs 64 --seed 1234 --tau 0.99"
echo start $(date)
for CFG in "nodist_seed1234 --use_hops 1 --use_dist 0" "nohop_seed1234 --use_hops 0 --use_dist 1" "nodistnohop_seed1234 --use_hops 0 --use_dist 0"; do
  set -- $CFG; t=$1; shift
  $PY -u -m pgagp.train.po_bt $COMMON "$@" --ckpt_tag $t > $R/$t.log 2>&1
  echo training $t done $(date)
  CK=$R/$t/best.pt
  ( $PY -u scripts/eval_policy.py --ckpt $CK --split test --K 16 --level 3 > $E/policy_${t}_test.log 2>&1
    DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $CK --split test --stride 5 > $E/geo_${t}.log 2>&1 &
    DEV=cpu $PY -u scripts/stage5_split.py --ckpt $CK --split test --stride 5 --controls 0 --exclude_dups $E/test_dup_hashes.txt --tag $t > $E/stage5_${t}.log 2>&1 &
    wait; echo eval $t done $(date) ) &
done
wait
echo DONE $(date)
