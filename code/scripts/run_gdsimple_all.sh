#!/bin/bash
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp; export DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL
R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; MAIN=$R/s1_pghops_seed1234/best.pt
echo start $(date)
DEV=cpu $PY -u scripts/stage5_split.py --ckpt $MAIN --split agp2013_gDsimple --stride 1 --core_only 0 --controls 1 --tag s1_pghops_seed1234_all > $E/stage5_agp2013_gDsimple_all_zeroshot.log 2>&1 &
for s in 1234 11 22; do
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/holes_ft_seed$s/last.pt --split agp2013_gDsimple --stride 1 --core_only 0 --controls 0 --tag holes_ft_seed${s}_all > $E/stage5_agp2013_gDsimple_all_holesft$s.log 2>&1 &
done
wait; echo DONE $(date)
