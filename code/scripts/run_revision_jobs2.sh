#!/bin/bash
# Revision jobs, second batch (30 Dec 2026), started inside tmux:  bash ~/Radno/MLAG/code/PGAGP/scripts/run_revision_jobs2.sh
#  A. stronger stop probe (attention pooling) on the frozen seed-1234 policy, thresholds read off test and fixed on dev.
#     Pre-registered in eval/stronger_probe_prereg.md.
#  B. encoder width d = 192, same protocol as the other encoder variants, then its stop head.
#     Pre-registered in the addendum of eval/capacity_ablation_prereg.md, with a go/no-go rule from a 2-epoch smoke test.
set -u
export HOME=/home/dseverdi PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp DATASET_PATH=/home/dseverdi/Radno/MLAG/dataset/AGPIL PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/dseverdi/.conda/envs/MLAG/bin/python; R=$PGAGP_CACHE/runs; E=$PGAGP_CACHE/eval
cd /home/dseverdi/Radno/MLAG/code/PGAGP
{
echo "start $(date)"
# ---------------------------------------------------------------- A: stronger probe
t=stophead_attn_seed1234
if [ ! -e $R/$t/best.pt ]; then
  $PY -u scripts/stophead_train.py --init $R/s1_pghops_seed1234/best.pt --tag $t --epochs 12 --stop_kind attn --seed 0 > $R/$t.log 2>&1; echo "train $t rc=$? $(date)"
fi
for h in stophead_seed1234 $t; do
  for i in 0 1 2 3; do $PY -u scripts/stophead_probs.py --ckpt $R/$h/best.pt --split test --shard $i/4 > $E/stopprobs_${h}_test_shard$i.log 2>&1 || echo "probs test $h shard $i FAILED"; done; echo "probs test $h $(date)"
done
for i in 0 1 2 3; do $PY -u scripts/stophead_probs.py --ckpt $R/stophead_seed1234/best.pt --split dev --exact 1 --shard $i/4 > $E/stopprobs_stophead_seed1234_dev_shard$i.log 2>&1 & done; wait; echo "probs dev (exact cut) stophead_seed1234 $(date)"
for i in 0 1 2 3; do $PY -u scripts/stophead_probs.py --ckpt $R/$t/best.pt --split dev --shard $i/4 > $E/stopprobs_${t}_dev_shard$i.log 2>&1 || echo "probs dev $t shard $i FAILED"; done; echo "probs dev $t $(date)"
$PY -u scripts/stophead_calibration.py --tags stophead_seed1234 $t --names "small head" "attention head" > $E/stronger_probe_table.log 2>&1; echo "calibration rc=$? $(date)"; cat $E/stronger_probe_table.log
echo "A DONE $(date)"
# ---------------------------------------------------------------- B: width 192
v=D192; ts=smokecap_${v}_seed1234; tf=cap_${v}_seed1234
if [ ! -e $R/$tf/best.pt ]; then
  s0=$(date +%s); bash scripts/run_capacity_ablation.sh smoke $v > $R/${ts}_driver.log 2>&1; s1=$(date +%s); cat $R/${ts}_driver.log
  dur=$((s1-s0)); peak=$(sort -n $R/$ts.gpumem 2>/dev/null | tail -1)
  echo "smoke $v: $dur s for 2 epochs with start-up, peak GPU ${peak:-?} MiB, projected $((dur*100/3600)) h for 200 epochs"
  if grep -q "TRAIN FAILED" $R/${ts}_driver.log || grep -q -i "out of memory" $R/$ts.log || [ $((dur*100)) -gt 43200 ]; then
    echo "NO-GO for $v by the pre-registered rule (failed, out of memory, or more than 12 h). See $R/$ts.log"
  else
    echo "GO for $v $(date)"; bash scripts/run_capacity_ablation.sh full $v
  fi
fi
if [ -e $R/$tf/last.pt ] && [ "$(grep -c '^\[epoch\]' $R/$tf.log 2>/dev/null)" -ge 200 ]; then
  t=stophead_cap_$v
  if [ ! -e $R/$t ]; then
    $PY -u scripts/stophead_train.py --init $R/$tf/best.pt --tag $t --epochs 8 > $R/$t.log 2>&1; echo "train $t rc=$? $(date)"
    for i in 0 1 2 3; do DEV=cpu $PY -u scripts/stophead_sweep.py --ckpt $R/$t/best.pt --split test --shard $i/4 > $E/${t}_test_shard$i.log 2>&1 & done; wait; echo "sweep $t done $(date)"
  fi
fi
echo "ALL DONE $(date)"
} 2>&1 | tee -a $R/revision_jobs2_driver.log
