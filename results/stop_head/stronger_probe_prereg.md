# Stronger stop probe, written 2026-12-30 before any run

IEEE Access revision (Access-2026-62784), Reviewer 2, concern 1 ("the upper limit of the coverage information carried by
the geometric representation itself"). Two rounds of internal review named the small stop head as an open point.

## Question
Does a stronger probe of the same frozen state need fewer guards than the small stop head for the same pass rate?

## Run
Frozen main policy, seed 1234 (runs/s1_pghops_seed1234/best.pt). One new head, `--stop_kind attn`: tokens
W_H H_t + W_d dyn_t for every triangle, four queries that depend on the decoder context q, multi-head attention pooling
(4 heads), then an MLP on the pooled vectors and on the inputs of the small head [q, max dyn, mean dyn]. About nine
times the parameters of the small head. Training as for the small head (binary cross-entropy, Adam, learning rate 1e-3,
batch 32, train split), 12 epochs instead of 8 because the head is larger, checkpoint with the lowest dev loss, head
seed 0. One architecture, one configuration.

## Measures
On the 1,819 core test polygons, guard ratio at pass rates of 90, 95, 98 and 99%:
(a) thresholds read off the test set, as in the stop-head table of the paper (same read-out, interpolated in pass rate);
(b) thresholds fixed on the dev split (smallest threshold whose dev pass rate reaches the target), then the test pass
    rate and the test guard ratio at that threshold. The small head is measured the same way for comparison.
Premium = guard ratio at a 99% pass rate over the exact 99% cut of the same order (1.127).

## Expected reading, fixed in advance
The premium at a 99% pass rate stays large: at least 35%, against 56% for the small head. A gain of a few points up to
about 15 points is plausible. Dev-fixed thresholds give test pass rates within about one point of the target and guard
ratios close to those of (a).

## If the reading fails
If the premium falls below 28% (half of the small head's), the probe and not the state explains a large part of the
price. We then stop, report before any text is written, and the abstract's 44-56% gets a qualifier.
If the new head's dev loss is not below the small head's (0.1094), the stronger probe did not train better; we report
this and draw no conclusion from its guard ratios.

## Stop rule
No second architecture and no tuning after the test numbers are seen.

## Cost
About 20 minutes of GPU and about 15 minutes of CPU (exact coverage on the dev split).
