#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--epochs 200 --batch_size 32 --K 8 --level 3 --use_hops 1 --seed 1234 --eval_every 2 --save_every 10"
# Arm A1: uncapped coverage reward (tau = 1.0), main config otherwise (credit + hops), from scratch
run_tau1() { $PY -u -m pgagp.train.po_bt $COMMON --pg_weight 1.0 --tau 1.0 --rho 3.0 --ckpt_tag s1_pghops_tau1_seed1234 > $R/s1_pghops_tau1_seed1234.log 2>&1; }
# Arm B: geo-free REMOVE action, hops, no per-step credit, initialised from the 200-epoch main model
run_rm()   { $PY -u -m pgagp.train.po_bt $COMMON --pg_weight 0 --remove 1 --init $R/s1_pghops_seed1234/best.pt --ckpt_tag hopsrm_seed1234 > $R/hopsrm_seed1234.log 2>&1; }
# Arm A2: gate moved to tau = 0.999
run_tau999() { $PY -u -m pgagp.train.po_bt $COMMON --pg_weight 1.0 --tau 0.999 --rho 3.0 --ckpt_tag s1_pghops_tau999_seed1234 > $R/s1_pghops_tau999_seed1234.log 2>&1; }
evalrun() { t=$1; tau=${2:-0.99}
  $PY -u scripts/eval_policy.py --ckpt $R/$t/best.pt --split test --K 16 --level 3 --tau $tau > $E/policy_${t}_test.log 2>&1
  DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $R/$t/best.pt --split test --stride 5 > $E/geo_${t}.log 2>&1
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/$t/best.pt --split test --stride 5 --controls 0 --exclude_dups $E/test_dup_hashes.txt > $E/stage5_${t}.log 2>&1
}
echo "start $(date)"
run_tau1 & run_rm & wait
echo "pair1 done $(date)"
run_tau999 &
evalrun s1_pghops_tau1_seed1234 1.0 &
evalrun hopsrm_seed1234 0.99 &
wait
echo "pair2 done $(date)"
evalrun s1_pghops_tau999_seed1234 0.999
echo DONE
