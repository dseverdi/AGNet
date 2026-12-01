#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MAIN=$R/s1_pghops_seed1234/best.pt; TV=/mnt/hdd/research/MLAG/osijek/tvrdja/tvrdja_s4.pol
echo "start $(date)"
PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp $PY -u scripts/build_hole_splits.py > $R/build_hole_splits.log 2>&1
# Rung 0 (CPU): zero-shot Stage 5 on the hole families, stride 5 by name (= the held-out polygons of rung 1)
for sp in agp2013_gB agp2013_gDortho agp2013_gDsimple; do
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $MAIN --split $sp --stride 5 --core_only 0 --controls 1 --tag s1_pghops_seed1234 > $E/stage5_${sp}_zeroshot.log 2>&1 &
done
# Rung 2 (GPU, minutes): instance fine-tune on Tvrdja, main config, 3 seeds
for s in 1234 11 22; do
  $PY -u -m pgagp.train.po_bt --split tvrdja_s4 --dev_split tvrdja_s4 --epochs 300 --eval_every 10 --save_every 100 --batch_size 1 --K 8 --level 3 --use_hops 1 --pg_weight 1.0 --lr 5e-5 --init $MAIN --seed $s --ckpt_tag tvrdja_ft_seed$s > $R/tvrdja_ft_seed$s.log 2>&1
  for ck in best last; do DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/tvrdja_ft_seed$s/$ck.pt --split tvrdja_s4 --files $TV --opt_pg 49 --core_only 0 --controls 0 --tag tvrdja_ft_seed${s}_$ck > $E/stage5_tvrdja_ft_seed${s}_$ck.log 2>&1 & done
done
echo "rung2 trained $(date)"
# Rung 1 (GPU, hours): hole-family fine-tune on holes_tr (gB + gD-ortho minus the stride-5 evaluation polygons) + AGPIL replay; last.pt is the pre-registered checkpoint
$PY -u -m pgagp.train.po_bt --split holes_tr+train:400 --dev_split holes_dv --epochs 50 --eval_every 2 --save_every 10 --batch_size 32 --token_budget 1230000 --K 8 --level 3 --use_hops 1 --pg_weight 1.0 --lr 5e-5 --init $MAIN --seed 1234 --ckpt_tag holes_ft_seed1234 > $R/holes_ft_seed1234.log 2>&1
wait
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
