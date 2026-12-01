#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MAIN=$R/s1_pghops_seed1234/best.pt; TV=/mnt/hdd/research/MLAG/osijek/tvrdja/tvrdja_s4.pol
COMMON="--epochs 200 --batch_size 32 --K 8 --level 3 --use_hops 1 --pg_weight 1.0 --eval_every 2 --save_every 10"
echo "start $(date)"
# (iii) CPU: Stage 5 with the 400-epoch main model on the 366 core (one model throughout)
DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/s1_pghops_seed1234_e400/best.pt --split test --stride 5 --controls 0 --exclude_dups $E/test_dup_hashes.txt --tag s1_pghops_seed1234_e400 > $E/stage5_s1_pghops_seed1234_e400.log 2>&1 &
# (i) GPU: positive control - coverage fraction in the state, main config otherwise, from scratch, seed 1234
covrun() { $PY -u -m pgagp.train.po_bt $COMMON --cov_state 1 --seed 1234 --ckpt_tag covstate_seed1234 > $R/covstate_seed1234.log 2>&1; }
# (ii) GPU: two more hole-family fine-tune seeds
hft() { s=$1; $PY -u -m pgagp.train.po_bt --split holes_tr+train:400 --dev_split holes_dv --eval_bs 6 --epochs 50 --eval_every 2 --save_every 10 --batch_size 32 --token_budget 1230000 --K 8 --level 3 --use_hops 1 --pg_weight 1.0 --lr 5e-5 --init $MAIN --seed $s --ckpt_tag holes_ft_seed$s > $R/holes_ft_seed$s.log 2>&1; }
hft_eval() { s=$1; FT=$R/holes_ft_seed$s/last.pt
  for sp in agp2013_gDsimple agp2013_gB agp2013_gDortho; do DEV=cpu $PY -u scripts/stage5_split.py --ckpt $FT --split $sp --stride 5 --core_only 0 --controls 0 --tag holes_ft_seed$s > $E/stage5_${sp}_holesft$s.log 2>&1 & done
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $FT --split tvrdja_s4 --files $TV --opt_pg 49 --core_only 0 --controls 0 --tag holes_ft_seed$s > $E/stage5_tvrdja_holesft$s.log 2>&1 &
  $PY -u scripts/eval_policy.py --ckpt $FT --split test --K 16 --level 3 > $E/policy_holes_ft_seed${s}_test.log 2>&1
  DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $FT --split test --stride 5 > $E/geo_holes_ft_seed$s.log 2>&1; }
covrun &
( hft 11; hft_eval 11; hft 22; hft_eval 22 ) &
wait
echo "training done $(date)"
CK=$R/covstate_seed1234/best.pt
$PY -u scripts/eval_policy.py --ckpt $CK --split test --K 16 --level 3 > $E/policy_covstate_seed1234_test.log 2>&1
DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $CK --split test --stride 5 > $E/geo_covstate_seed1234.log 2>&1 &
DEV=cpu $PY -u scripts/stage5_split.py --ckpt $CK --split test --stride 5 --controls 0 --exclude_dups $E/test_dup_hashes.txt --tag covstate_seed1234 > $E/stage5_covstate_seed1234.log 2>&1 &
$PY -u scripts/ckpt_frontier.py --run covstate_seed1234 --split test --stride 5 --procs 6 > $E/frontier_covstate_seed1234.log 2>&1
wait
echo DONE $(date)
