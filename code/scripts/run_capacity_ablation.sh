#!/bin/bash
# Capacity ablation for the IEEE Access revision (Reviewer 2, concern 1): encoder depth and global attention.
# Usage: run_capacity_ablation.sh smoke   (2 epochs per variant, reports GPU memory and seconds per epoch)
#        run_capacity_ablation.sh full    (200 epochs per variant, then the evaluation of the interventions table)
# Pre-registered reading: /mnt/hdd/research/MLAG/pgagp/eval/capacity_ablation_prereg.md
set -u
export HOME=/home/dseverdi
cd /home/dseverdi/Radno/MLAG/code/PGAGP
PY=/home/dseverdi/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE=${1:-full}; VARIANTS=${2:-"L3 L8 A0 A2h8"}
if [ "$MODE" = smoke ]; then EPOCHS=2; PRE=smokecap; else EPOCHS=200; PRE=cap; fi
COMMON="--epochs $EPOCHS --batch_size 32 --K 8 --level 3 --use_hops 1 --pg_weight 1.0 --seed 1234 --eval_every 2 --save_every 10 --rho 3.0"
variant_args() { case $1 in L3) echo "--enc_layers 3";; L8) echo "--enc_layers 8";; A0) echo "--enc_glob 0";; A2h8) echo "--enc_glob 2 --enc_heads 8";; D192) echo "--d_model 192";; *) echo "unknown variant $1" >&2; exit 2;; esac; }
train() { v=$1; t=${PRE}_${v}_seed1234
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > $R/$t.gpumem 2>/dev/null & mon=$!
  $PY -u -m pgagp.train.po_bt $COMMON $(variant_args $v) --ckpt_tag $t > $R/$t.log 2>&1; rc=$?
  kill $mon 2>/dev/null
  echo "train $t rc=$rc peak_gpu_mib=$(sort -n $R/$t.gpumem | tail -1) $(date)"; return $rc; }
eval_gpu() { t=$1; $PY -u scripts/eval_policy.py --ckpt $R/$t/best.pt --split test --K 16 --level 3 --tau 0.99 > $E/policy_${t}_test.log 2>&1; echo "eval_policy $t rc=$? $(date)"; }
eval_cpu() { t=$1
  DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $R/$t/best.pt --split test --stride 5 > $E/geo_${t}.log 2>&1; echo "geo_baselines $t rc=$? $(date)"
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/$t/best.pt --split test --stride 5 --controls 0 --exclude_dups $E/test_dup_hashes.txt > $E/stage5_${t}.log 2>&1; echo "stage5 $t rc=$? $(date)"; }
echo "start mode=$MODE variants=$VARIANTS $(date)"
for v in $VARIANTS; do
  t=${PRE}_${v}_seed1234
  train $v || { echo "TRAIN FAILED $t, see $R/$t.log"; continue; }
  if [ "$MODE" = full ]; then eval_gpu $t; eval_cpu $t & fi
done
wait
echo "DONE $(date)"
