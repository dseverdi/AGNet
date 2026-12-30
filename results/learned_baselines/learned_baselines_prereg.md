# Learned baselines on T366: protocol fixed before the run (written 2026-12-28)

Purpose: answer reviewer 2, concern 2 (no comparison with learning-based baselines: reinforcement learning, evolutionary
algorithms, grid-based Q-learning). Script: `scripts/learned_baselines.py`; runner: `scripts/run_learned_baselines.sh`.

## What is compared
Polygons: T366, the selection of `stage5_split.py` (test split, every 5th polygon by name, core families, closed point
optimum, duplicates in `test_dup_hashes.txt` excluded). Candidate set and witness matrix: the policy's own (level 3
lattice plus vertices, 1000 witnesses), read from the cache.

Both new methods are trained separately on every polygon and read the candidate-by-witness visibility matrix. The
policy reads no visibility. They therefore belong beside greedy with visibility, not beside the geometry-only orderings.

1. Tabular Q-learning (`ql`): the loop of `scripts/tvrdja_qlearning.py` with the candidate set in place of grid cells.
   State (step, covered-fraction bucket, 20 buckets); action: an unused candidate; epsilon-greedy 0.3 to 0.02 linear;
   alpha 0.1; gamma 1; episode cap int(0.34 T) + 2 (the policy's cap). Reward: the policy's training reward paid per
   step (tau 0.99, lambda 1, rho 3). Budgets: 60,000 episodes (primary) and 15,000 episodes (the budget of the Tvrdja
   reconstruction). Seed 1234.
2. Genetic algorithm (`ga`): set covering after Beasley and Chu (1996), unit costs; population 100; 5,000 children;
   binary tournament; fusion crossover; 2-bit mutation; greedy feasibility operator; removal of redundant guards;
   cover target: all witnesses (the target of the existing greedy row). Seed 1234.
3. Greedy with visibility (`wg`): recomputed as a check; it must reproduce the `wgreedy` columns of
   `stage5_s1_pghops_seed1234_test.csv`.

Scoring: the Stage 5 functions, unchanged. Reported per method: guards at the method's own stop with exact coverage and
pass rate at 99%; guards at the oracle cut at 99% exact coverage; the same after removal; share of polygons where the
sequence ended short and greedy completion was applied; seconds per polygon. Ratios are to OPT_PG. Rows taken from
existing files: policy and REINFORCE (`stage5_s1_pghops_seed1234_test.csv`, `stage5_reinforce_seed1234_test.csv`),
greedy, hop-FPS, random.

## What was seen before fixing the protocol (pilot, disclosed)
Smoke test on three T366 polygons (min-184-1, min-46-1, rand-100-100) and calibration on three dev polygons
(rand-114-15, rand-130-68, rand-142-5). Files: `learned_baselines_smoke*_test.csv`, `learned_baselines_calib_*_dev.csv`.
- `wg` reproduced the existing greedy row on the three test polygons (40, 9, 15 guards).
- On the three dev polygons, raising the Q-learning budget from 15,000 to 60,000 episodes lowered the guards at the
  oracle cut from 31, 29, 50 to 22, 27, 37 (optimum 15, 18, 19). The budget matters, so two budgets are reported.
- Raising the genetic algorithm from 5,000 to 20,000 children did not change the witness-level cover (13, 14, 17), so
  5,000 is kept.
- Both reward variants of Q-learning (ours, and marginal coverage alone) gave similar counts on the three test polygons;
  the policy's reward is used because it gives the tabular learner the same objective as the policy.

## Expected reading, written before the run
- Genetic algorithm: within about 0.05 of greedy with visibility at the oracle cut (greedy: 0.981 x OPT_PG on T366),
  hence below the policy's 1.127. On some polygons a tighter witness cover leaves exact coverage under 99% and
  completion adds guards; the share of such polygons is reported.
- Q-learning, 60,000 episodes: 1.4 to 2.0 x OPT_PG at the oracle cut and 1.15 to 1.45 after removal, above the policy
  (1.127 and 1.054). At 15,000 episodes it needs more guards than at 60,000.
- Consequence for the paper if the reading holds: per-instance learners that see visibility do not change the picture;
  the evolutionary method behaves like greedy, and the tabular learner needs more guards than the geometry-only policy
  although it sees coverage. The paper's claim concerns what geometry alone determines and is not a claim that the
  policy beats methods with visibility.
- If Q-learning at 60,000 episodes reaches the policy's count at the oracle cut (ratio at most 1.127): report it as
  measured and say in the text that a per-instance learner with visibility matches the policy's placement.

## Stop rule
One run per setting, one seed. No further budgets, reward variants or hyper-parameter changes after the T366 results
are read. Any failure of the `wg` check stops the comparison until the cause is found.
