#!/bin/bash
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp; export DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL
R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; MAIN=$R/s1_pghops_seed1234/best.pt
echo start $(date)
$PY -u scripts/stophead_train.py --init $MAIN --tag stophead_seed1234 --epochs 8 > $R/stophead_seed1234.log 2>&1
echo training done $(date)
for i in 0 1 2 3; do DEV=cpu $PY -u scripts/stophead_sweep.py --ckpt $R/stophead_seed1234/best.pt --split test --shard $i/4 > $E/stophead_test_shard$i.log 2>&1 & done
wait; echo test sweep done $(date)
for i in 0 1 2 3; do DEV=cpu $PY -u scripts/stophead_sweep.py --ckpt $R/stophead_seed1234/best.pt --split large --shard $i/4 > $E/stophead_large_shard$i.log 2>&1 & done
wait; echo DONE $(date)
