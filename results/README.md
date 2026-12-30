# results

Per-polygon outputs of the evaluation scripts, named `<script>_<model>_<split>.csv`. Files with the prefixes below are in `evaluation/`, `single_query_inference/` and `stop_head/`.

| prefix or folder | content |
|---|---|
| `policy_*` | the policy's own stop (`eval_policy.py`) |
| `geo_baselines_*` | cuts at 99% and 100% witness coverage for the policy order and the geometry-only orderings (hop-FPS, Euclidean FPS, reflex-first, random, untrained, Fisk) |
| `stage5_*` | single-query inference (cut on exact coverage, then removal), with random, hop-FPS and greedy-with-visibility controls |
| `stophead_*` | stop-head threshold sweeps |
| `stronger_probe_*` (in `stop_head/`) | the attention head, a larger stop head on the same frozen policy, and both heads with thresholds fixed on the dev split (`stophead_probs.py`, `stophead_calibration.py`); `stronger_probe_prereg.md` is the note written before the run |
| `frontier_*`, `kcurve_*` | checkpoint and guard-count curves |
| `open_checks_*` | hand-crafted orderings with a corner placement, exact cut with removal, and the matched optimum (`open_checks.py`) |
| `per_family_cut99_T366.csv` (in `evaluation/`) | guard ratio at the 99% witness cut per generator family on the 366 test polygons, for the policy (five 400-epoch seeds) and the hand-crafted orderings, computed from the `geo_baselines_*` and `open_checks_*` files |
| `twostage_tau999_table.csv` (in `evaluation/`) | the seed-1234 policy continued for 200 epochs with the reward target tau = 0.999 (per-polygon files `*_s1_pghops_seed1234_tau999stage2_test.csv`, launch script `code/scripts/run_twostage_tau999.sh`), next to the seed-1234 policy, its continuation with tau = 0.99 and the run with tau = 0.999 from the start: own stop, pass rate, coverage sd, oracle cut, redundancy and single-query inference |
| `own_stop_reward_*` | witness coverage of the learned order around the own stop (`own_stop_reward.py`) |
| `benchmark/` | certified optima, audits, paper-1 reference corrections and appendix tables |
| `transfer/` | larger polygons and polygons with holes, zero-shot and fine-tuned; `holm_finetune_wilcoxon.csv` holds the nine paired Wilcoxon tests of the fine-tuned against the zero-shot policy (three seeds, three families with holes) with Holm-Bonferroni adjusted p-values |
| `tvrdja/` | the Tvrđa map polygon and all guard sets; `tvrdja_qlearning_paper_numbers.csv` holds the guard counts of the grid Q-learning agent, the policy and greedy under the same cut and removal |
| `salzburg/` | out-of-generator check on 400 Salzburg polygons |
| `positive_control/` | the covered-fraction state under a strict reward target |
| `training_objective/` | the REINFORCE arm |
| `encoder_size/` | the runs with another encoder size (revision, December 2026): own stop (`policy_cap_*`), cuts (`geo_baselines_cap_*`), single-query inference (`stage5_cap_*`), stop-head sweeps (`stophead_cap_*`), the summary tables `capacity_ablation_table.csv` and `capacity_stophead_table.csv`, `capacity_D192_summary.json` with the values of the run with twice the width and its paired comparisons with the seed-1234 policy, and `capacity_ablation_prereg.md`, the note written before the runs |
| `learned_baselines/` | tabular Q-learning (15,000 and 60,000 episodes) and the genetic algorithm on the 366 test polygons (`learned_baselines.py`), per polygon, with the summary tables behind the comparison table of the paper and `learned_baselines_prereg.md`, the note written before the runs |

Models are named as follows. `cap_<variant>_seed1234` are the runs with another encoder size: `L3` and `L8` have three and eight message-passing blocks, `A0` has no self-attention block, `A2h8` has two self-attention blocks of eight heads, and `D192` has twice the width (d = 192, encoder and decoder). `s1_pghops_seed<S>` is the main policy (200 epochs), `_e400` the 400-epoch continuation, `tau1` and `tau999` the reward-target arms, `hopsrm` the removal action, `covstate` the covered-fraction positive control, `holes_ft` the policy fine-tuned on polygons with holes, and `plain` and `hopsonly` the distance-input ablations.

`recompute_t366.py`, `recompute_tables_2_4_5.py` and `timing_cold.py` recompute table entries and timings from these files.
