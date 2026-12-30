# Capacity ablation, written 2026-12-28 before any run

IEEE Access revision (Access-2026-62784), Reviewer 2, concern 1: the missed stop is attributed to the lack of a coverage
signal in the geometric state, but limits of the architecture (encoder depth, global aggregation) were not ruled out.

## Question
Does the policy stop at the 99% target once the encoder has more (or less) capacity, with the state unchanged?

## Runs
Main configuration (hop feature, per-step credit, tau 0.99, rho 3, K 8, batch 32, 200 epochs, seed 1234, best.pt by dev
reward). Only the encoder changes. Base: 5 message-passing layers, 1 global-attention block, 4 heads.
- cap_L3_seed1234:   3 message-passing layers
- cap_L8_seed1234:   8 message-passing layers
- cap_A0_seed1234:   no global attention
- cap_A2h8_seed1234: 2 global-attention blocks, 8 heads
One seed per variant, as for the other interventions of the interventions table.

## Measures (same protocol as the interventions table)
Own stop on the test polygons with exact coverage (guard ratio, pass rate at 99%), oracle cut at 99% on every fifth test
polygon (witness coverage), redundancy at the own stop. In addition the stop head of the paper trained on each variant
and its extra guards at a 99% pass rate.

## Criterion (the paper's own definition)
A variant repairs the stop if its pass rate is close to 100% (we fix: at least 95%) and it places no more guards than
the stop head needs for the same pass rate.

## Expected reading, fixed in advance
No variant repairs the stop. Pass rates stay far from 100% (we expect 55% to 85%, the range in which seeds of the main
configuration fall). The oracle-cut ratio may move by a few points of guard ratio. The stop-head premium at a 99% pass
rate does not shrink to a few percent for any variant.

## If the reading fails
If a variant repairs the stop, we stop and report before any text is written, run one more seed of that variant, and
narrow the claim of the paper to the capacity that was tested.

## Stop rule
No variant and no seed is added after the results are seen, except the replication above.

## Cost
About 4 to 6 GPU hours per run on the RTX 2080 SUPER, one run at a time, plus CPU evaluation.

## Addendum 2026-12-30, written before the run (a deviation from the stop rule above)
One variant is added after the four results were seen: cap_D192_seed1234, width d = 192 (main: 96), everything else as
the main configuration. Reason: the external reviewer asked for "global attention dimensions", the four runs kept the
width, and both internal referees named this gap. Same measures and same criterion. Expected reading: no repair (pass
rate below 95%, or more guards than the stop head needs for that pass rate). The stop head of the paper is trained on
its frozen state as for the other variants. Go/no-go from a 2-epoch smoke test: no run if it does not fit in 8 GB at
batch 32 or if 200 epochs would take more than 12 hours. No further variant is added.
