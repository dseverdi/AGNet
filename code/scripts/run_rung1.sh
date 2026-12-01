#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MAIN=$R/s1_pghops_seed1234/best.pt; TV=/mnt/hdd/research/MLAG/osijek/tvrdja/tvrdja_s4.pol
echo "rung1 start $(date)"
rm -rf $R/holes_ft_seed1234
$PY -u -m pgagp.train.po_bt --split holes_tr+train:400 --dev_split holes_dv --eval_bs 6 --epochs 50 --eval_every 2 --save_every 10 --batch_size 32 --token_budget 1230000 --K 8 --level 3 --use_hops 1 --pg_weight 1.0 --lr 5e-5 --init $MAIN --seed 1234 --ckpt_tag holes_ft_seed1234 > $R/holes_ft_seed1234.log 2>&1
echo "rung1 trained $(date)"
FT=$R/holes_ft_seed1234/last.pt
for sp in agp2013_gDsimple agp2013_gB agp2013_gDortho; do
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $FT --split $sp --stride 5 --core_only 0 --controls 0 --tag holes_ft_seed1234 > $E/stage5_${sp}_holesft.log 2>&1 &
done
DEV=cpu $PY -u scripts/stage5_split.py --ckpt $FT --split tvrdja_s4 --files $TV --opt_pg 49 --core_only 0 --controls 0 --tag holes_ft_seed1234 > $E/stage5_tvrdja_holesft.log 2>&1 &
$PY -u scripts/eval_policy.py --ckpt $FT --split test --K 16 --level 3 > $E/policy_holes_ft_seed1234_test.log 2>&1
DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $FT --split test --stride 5 > $E/geo_holes_ft_seed1234.log 2>&1
wait
echo DONE $(date)
