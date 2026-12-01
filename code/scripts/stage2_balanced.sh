#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY scripts/dev_eval_ref2.py $R/s1_pghops_seed1234/best.pt s2bal_dv 2>/dev/null > $E/s2bal_ref_dev.json; cat $E/s2bal_ref_dev.json
$PY -u -m pgagp.train.po_bt --init $R/s1_pghops_seed1234/best.pt --split s2bal_tr+train:477 --dev_split s2bal_dv --epochs 30 --batch_size 32 --token_budget 1230000 --K 8 --pg_weight 1.0 --use_hops 1 --lr 5e-5 --eval_every 1 --family_shares '{"ortho": 0.4666, "randvon": 0.0266, "randsimple": 0.0068, "replay": 0.5}' --select fixedcov --ckpt_tag s2_bal_seed1234 --seed 1234 > $R/s2_bal_seed1234.log 2>&1
for sp in large test; do $PY -u scripts/eval_policy.py --ckpt $R/s2_bal_seed1234/best.pt --split $sp --K 4 --level 3 > $E/policy_s2_bal_seed1234_$sp.log 2>&1; done
DEV=cuda $PY -u scripts/geo_baselines.py --ckpt $R/s2_bal_seed1234/best.pt --split large --stride 1 > $E/geo_large_s2bal.log 2>&1
DEV=cuda $PY -u scripts/geo_baselines.py --ckpt $R/s1_pghops_seed1234/best.pt --split large --stride 1 > $E/geo_large_hops_v2.log 2>&1
echo DONE
