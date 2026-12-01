#!/bin/bash
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp; export DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL
R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
for sp in test large; do for i in 0 1 2 3; do DEV=cpu $PY -u scripts/stophead_sweep.py --ckpt $R/stophead_seed1234/best.pt --split $sp --shard $i/4 > $E/stophead_${sp}_shard$i.log 2>&1 & done; wait; done; echo DONE $(date)
