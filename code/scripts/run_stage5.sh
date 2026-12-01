#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; E=/mnt/hdd/research/MLAG/pgagp/eval; R=/mnt/hdd/research/MLAG/pgagp/runs
while pgrep -f run_e400_and_hopsonly11.sh > /dev/null || pgrep -f run_stage3b.sh > /dev/null; do sleep 300; done
echo "start $(date)"
for t in s1_pghops_seed1234 full_L3_seed1234 hopsonly_seed1234; do
  DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/$t/best.pt --split test --stride 5 --exclude_dups $E/test_dup_hashes.txt > $E/stage5_$t.log 2>&1 &
done
wait
DEV=cpu $PY -u scripts/stage5_split.py --ckpt $R/s1_pghops_seed1234/best.pt --split test --stride 1 --controls 0 --exclude_dups $E/test_dup_hashes.txt --tag s1_pghops_seed1234_full > $E/stage5_full.log 2>&1
echo DONE
