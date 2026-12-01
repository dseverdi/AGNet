#!/bin/bash
cd ~/Radno/MLAG/code/PGAGP
export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL
for S in 1234 11 22 33 44; do
  ~/.conda/envs/MLAG/bin/python scripts/geo_baselines_thr.py --ckpt /mnt/hdd/research/MLAG/pgagp/runs/s1_pghops_seed${S}_e400/best.pt --split test --stride 5 > /mnt/hdd/research/MLAG/pgagp/eval/geo_thr_seed${S}.log 2>&1
done
echo ALLDONE >> /mnt/hdd/research/MLAG/pgagp/eval/geo_thr_seed44.log
