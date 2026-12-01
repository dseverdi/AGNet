# results

Per-polygon outputs of the evaluation scripts, named `<script>_<model>_<split>.csv`. Files with the prefixes below are in `evaluation/`, `single_query_inference/` and `stop_head/`.

| prefix or folder | content |
|---|---|
| `policy_*` | the policy's own stop (`eval_policy.py`) |
| `geo_baselines_*` | cuts at 99% and 100% witness coverage for the policy order and the geometry-only orderings (hop-FPS, Euclidean FPS, reflex-first, random, untrained, Fisk) |
| `stage5_*` | single-query inference (cut on exact coverage, then removal), with random, hop-FPS and greedy-with-visibility controls |
| `stophead_*` | stop-head threshold sweeps |
| `frontier_*`, `kcurve_*` | checkpoint and guard-count curves |
| `open_checks_*` | hand-crafted orderings with a corner placement, exact cut with removal, and the matched optimum (`open_checks.py`) |
| `own_stop_reward_*` | witness coverage of the learned order around the own stop (`own_stop_reward.py`) |
| `benchmark/` | certified optima, audits, paper-1 reference corrections and appendix tables |
| `transfer/` | larger polygons and polygons with holes, zero-shot and fine-tuned |
| `tvrdja/` | the Tvrđa map polygon and all guard sets |
| `salzburg/` | out-of-generator check on 400 Salzburg polygons |
| `positive_control/` | the covered-fraction state under a strict reward target |
| `training_objective/` | the REINFORCE arm |

Models are named as follows. `s1_pghops_seed<S>` is the main policy (200 epochs), `_e400` the 400-epoch continuation, `tau1` and `tau999` the reward-target arms, `hopsrm` the removal action, `covstate` the covered-fraction positive control, `holes_ft` the policy fine-tuned on polygons with holes, and `plain` and `hopsonly` the distance-input ablations.

`recompute_t366.py`, `recompute_tables_2_4_5.py` and `timing_cold.py` recompute table entries and timings from these files.
