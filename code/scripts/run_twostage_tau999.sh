#!/bin/bash
# Two-stage reward target (single run, seed 1234): continue the 200-epoch main policy s1_pghops_seed1234
# (trained with tau = 0.99) for 200 further epochs with the reward target tau = 0.999.
# Same mechanism as s1_pghops_seed1234_e400 (run_e400_all.sh: --epochs 400 --resume .../last.pt), so the
# two runs differ in --tau only. Evaluation = evalrun of run_closing_arms.sh with --tau 0.999.
# Never writes into an existing run directory and never overwrites an existing evaluation file.
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval
export PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC=s1_pghops_seed1234; T=s1_pghops_seed1234_tau999stage2; TAU=0.999
COMMON="--epochs 400 --batch_size 32 --K 8 --level 3 --use_hops 1 --seed 1234 --eval_every 2 --save_every 10"

echo "start $(date)  commit $(git rev-parse --short HEAD)"
if [ -e $R/$T ] || [ -e $R/$T.log ]; then echo "ABORT: $R/$T or its log exists"; exit 1; fi
if [ ! -f $R/$SRC/last.pt ]; then echo "ABORT: $R/$SRC/last.pt missing"; exit 1; fi
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "ABORT: GPU in use"; nvidia-smi; exit 1; fi
for f in $E/policy_${T}_test.csv $E/policy_${T}_test.log $E/geo_baselines_${T}_test.csv $E/geo_${T}.log $E/stage5_${T}_test.csv $E/stage5_${T}.log; do
  if [ -e $f ]; then echo "ABORT: $f exists"; exit 1; fi
done
sha256sum $R/$SRC/last.pt

# stage 2: resume the epoch-200 state (model + optimiser), reward target from the command line
$PY -u -m pgagp.train.po_bt $COMMON --pg_weight 1.0 --tau $TAU --rho 3.0 --ckpt_tag $T --resume $R/$SRC/last.pt > $R/$T.log 2>&1
rc=$?
echo "train done $(date) rc=$rc epochs_logged=$(wc -l < $R/$T/log.jsonl)"
if [ $rc -ne 0 ] || [ "$(wc -l < $R/$T/log.jsonl)" -ne 200 ] || [ ! -f $R/$T/best.pt ]; then echo "FAILED: training incomplete, no evaluation"; exit 1; fi

evalrun() { t=$1; tau=$2
  [ -e $E/policy_${t}_test.csv ] && { echo "ABORT: policy csv exists"; return 1; }
  $PY -u scripts/eval_policy.py --ckpt $R/$t/best.pt --split test --K 16 --level 3 --tau $tau > $E/policy_${t}_test.log 2>&1
  echo "eval_policy done $(date) rc=$?"
  [ -e $E/geo_baselines_${t}_test.csv ] && { echo "ABORT: geo_baselines csv exists"; return 1; }
  DEV=cpu $PY -u scripts/geo_baselines.py --ckpt $R/$t/best.pt --split test --stride 5 > $E/geo_${t}.log 2>&1
  echo "geo_baselines done $(date) rc=$?"
  [ -e $E/stage5_${t}_test.csv ] && { echo "ABORT: stage5 csv exists"; return 1; }
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/$t/best.pt --split test --stride 5 --controls 0 --exclude_dups $E/test_dup_hashes.txt > $E/stage5_${t}.log 2>&1
  echo "stage5 done $(date) rc=$?"
}
evalrun $T $TAU
ls -la $E/policy_${T}_test.csv $E/geo_baselines_${T}_test.csv $E/stage5_${T}_test.csv
echo DONE
