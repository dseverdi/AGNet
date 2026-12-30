#!/bin/bash
# Learned baselines on T366 (reviewer request R2-2): tabular Q-learning at two episode budgets and a set-cover genetic
# algorithm, both on the policy's candidate set and with the cached visibility matrix. Protocol: eval/learned_baselines_prereg.md
# Usage: bash scripts/run_learned_baselines.sh [number of parallel shards, default 6]
set -u
export HOME=/home/dseverdi PGAGP_CACHE=/mnt/hdd/research/MLAG/pgagp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/dseverdi/.conda/envs/MLAG/bin/python; E=$PGAGP_CACHE/eval; N=${1:-6}
cd /home/dseverdi/Radno/MLAG/code/PGAGP
if ls $E/learned_baselines_T366_e*_test*.csv >/dev/null 2>&1; then echo "T366 result files exist already in $E; move them away first"; exit 1; fi
echo "start $(date) shards=$N"
for i in $(seq 0 $((N-1))); do
  ( nice -n 10 $PY -u scripts/learned_baselines.py --split test --stride 5 --exclude_dups $E/test_dup_hashes.txt --methods ql,ga,wg --episodes 60000 --tag T366_e60k --shard $i/$N > $E/learned_baselines_T366_e60k_s${i}of${N}.log 2>&1
    nice -n 10 $PY -u scripts/learned_baselines.py --split test --stride 5 --exclude_dups $E/test_dup_hashes.txt --methods ql --episodes 15000 --tag T366_e15k --shard $i/$N > $E/learned_baselines_T366_e15k_s${i}of${N}.log 2>&1 ) &
done
wait; echo "done $(date)"
