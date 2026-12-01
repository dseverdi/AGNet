#!/bin/bash
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; E=/mnt/hdd/research/MLAG/pgagp/eval; R=/mnt/hdd/research/MLAG/pgagp/runs
# wait for the GPU training driver so the timing arms run on an idle machine
while pgrep -f run_e400_and_hopsonly11.sh > /dev/null; do sleep 300; done
echo "GPU job finished $(date)"
$PY -u scripts/policy_proposals.py --ckpt $R/s1_pghops_seed1234/best.pt --split large --K 16 --level 3 > $E/proposals_hops_large.log 2>&1
$PY -u scripts/stage3b_warmstart.py --split test --proposals $E/proposals_s1_pghops_seed1234_test.pkl --procs 12 --threads 1 --tag _hops > $E/stage3b_test.log 2>&1
$PY -u scripts/stage3b_warmstart.py --split large --proposals $E/proposals_s1_pghops_seed1234_large.pkl --procs 12 --threads 1 --time_limit 1200 --tag _hops > $E/stage3b_large.log 2>&1
$PY -u scripts/stage3b_warmstart.py --split agp2013_gDortho --proposals $E/proposals_s1_pghops_seed1234_agp2013_gDortho.pkl --procs 12 --threads 1 --time_limit 1200 --core_only 0 --tag _hops > $E/stage3b_gDortho.log 2>&1
echo DONE
