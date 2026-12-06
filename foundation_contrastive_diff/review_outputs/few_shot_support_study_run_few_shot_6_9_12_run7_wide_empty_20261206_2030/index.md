# ICU support-format study: run_few_shot_6_9_12_run7_wide_empty

ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result): the support format and n may be chosen here, and the cross-validated table gives the F1 to expect from that choice. Heads and their epochs are chosen on synthetic validation.
Queries: all 100 pairs; supports from the other query groups (10 groups of patients), 5 draws per n. Scoring: |score| > 0.75, components > 250 px, one-to-many F1 averaged over the clinicians; 95% pair-bootstrap CI (1000 samples). Differences are paired against the `consensus_1` supports (the reference format).

Heads: dcama (epoch 14, val 0.615), fsdiff (epoch 14, val 0.601), memory (epoch 14, val 0.567), none (epoch 14, val 0.205)

## Support labels

| mode | how the clinicians' labels are given | pool pairs | of them without a label | n not possible |
|---|---|---|---|---|
| consensus_1 | pixels marked by >= 1 of 5 (union, no consensus) | 100 | 0 | - |
| majority_1 | union; sign disagreements: majority sign, a tie half each | 100 | 0 | - |
| split_1 | union; every pixel split between the signs by the clinicians' votes | 100 | 0 | - |
| consensus | pixels marked by >= 3 of 5 (reference format) | 88 | 0 | - |

## Mean clinician one-to-many F1 at n = 16 (difference vs `consensus_1`, 95% CI)

| supports | dcama | fsdiff | memory |
|---|---|---|---|
| consensus_1 | 0.402 | 0.455 | 0.402 |
| majority_1 | 0.405 (+0.003, -0.001 to +0.007) | 0.462 (+0.007, +0.001 to +0.014) | 0.409 (+0.006, +0.002 to +0.011) |
| split_1 | 0.403 (+0.001, -0.002 to +0.005) | 0.461 (+0.006, +0.000 to +0.012) | 0.409 (+0.006, +0.002 to +0.011) |
| consensus | 0.260 (-0.142, -0.180 to -0.108) | 0.345 (-0.110, -0.146 to -0.077) | 0.279 (-0.123, -0.158 to -0.087) |

Without supports: fsdiff_n0 0.266, none 0.155, arm_a_supervised 0.508

All support sizes (mean clinician one-to-many F1):

| supports | dcama n=4 | dcama n=16 | dcama n=64 | fsdiff n=4 | fsdiff n=16 | fsdiff n=64 | memory n=4 | memory n=16 | memory n=64 |
|---|---|---|---|---|---|---|---|---|---|
| consensus_1 | 0.390 | 0.402 | 0.413 | 0.422 | 0.455 | 0.456 | 0.390 | 0.402 | 0.425 |
| majority_1 | 0.390 | 0.405 | 0.417 | 0.436 | 0.462 | 0.465 | 0.395 | 0.409 | 0.430 |
| split_1 | 0.391 | 0.403 | 0.418 | 0.436 | 0.461 | 0.463 | 0.396 | 0.409 | 0.429 |
| consensus | 0.231 | 0.260 | 0.269 | 0.300 | 0.345 | 0.357 | 0.244 | 0.279 | 0.302 |

## Support format and n chosen on ICU, cross-validated over the 10 query groups

Per head, the support format and n with the best mean clinician F1 on the other groups' pairs are applied to each query group; the cross-validated F1 pools these held-out predictions, and the bootstrap repeats the whole choice on every resample. 'Best on all pairs' is what picking the best cell of the tables above reports; optimism = best on all pairs - cross-validated F1. A group's labels are never scored while its setting is chosen (they do serve as supports for the other groups, as in every table).

| head | settings compared | cross-validated F1 (95% CI) | best on all pairs | optimism | chosen in the folds | vs consensus_1 n16 | vs fsdiff_n0 | vs none | vs arm_a_supervised |
|---|---|---|---|---|---|---|---|---|---|
| dcama | 12 | 0.418 (0.342 to 0.474) | split_1 n64 0.418 | +0.000 | split_1 n64 x10 | +0.016 (-0.020 to +0.033) | +0.152 (+0.090 to +0.199) | +0.263 (+0.190 to +0.319) | -0.089 (-0.163 to -0.032) |
| fsdiff | 12 | 0.463 (0.405 to 0.516) | majority_1 n64 0.465 | +0.002 | majority_1 n64 x9, split_1 n64 x1 | +0.008 (-0.011 to +0.024) | +0.197 (+0.139 to +0.252) | +0.307 (+0.237 to +0.374) | -0.045 (-0.111 to +0.012) |
| memory | 12 | 0.430 (0.366 to 0.485) | majority_1 n64 0.430 | +0.000 | majority_1 n64 x10 | +0.027 (+0.002 to +0.043) | +0.164 (+0.110 to +0.211) | +0.274 (+0.206 to +0.344) | -0.078 (-0.146 to -0.018) |

![F1 per support mode](study.png)
