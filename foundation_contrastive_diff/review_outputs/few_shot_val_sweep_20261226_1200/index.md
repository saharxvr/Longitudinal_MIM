# Synthetic validation by score threshold

Selection manifest of run_few_shot_6_9_12_run7_wide_empty (8 pathology tasks). Heads: r7_fsdiff = fsdiff of run_few_shot_6_9_12_run7_wide_empty (epoch 14); rc_fsdiff = fsdiff of run_few_shot_6_9_12_run7_current (epoch 15)

## Pixel Dice (the selection metric) by threshold

Pooled signed Dice per task and draw (GT > 0.001, exact supports), task macro, mean over draws and over n = 1/4/16. Training selects epochs at 0.5.

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 | best |
|---|---|---|---|---|---|---|---|---|---|---|
| r7_fsdiff | 0.624 | 0.635 | 0.633 | 0.625 | 0.614 | 0.601 | 0.582 | 0.531 | 0.404 | 0.635 @0.1 |
| r7_fsdiff_n0 | 0.380 | 0.332 | 0.286 | 0.261 | 0.241 | 0.222 | 0.203 | 0.153 | 0.067 | 0.380 @0.05 |
| rc_fsdiff | 0.619 | 0.631 | 0.635 | 0.631 | 0.626 | 0.617 | 0.602 | 0.557 | 0.438 | 0.635 @0.2 |
| rc_fsdiff_n0 | 0.374 | 0.326 | 0.287 | 0.264 | 0.245 | 0.228 | 0.210 | 0.170 | 0.083 | 0.374 @0.05 |
| arm_a_supervised | 0.775 | 0.796 | 0.812 | 0.819 | 0.820 | 0.818 | 0.812 | 0.792 | 0.738 | 0.820 @0.4 |

## Region F1 (the ICU rule) by threshold, n = 16

Supports and references redrawn as annotation-tool ellipses; |score| > t, components > 250 px; one-to-many F1 per task, mean of the tasks.

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 | best |
|---|---|---|---|---|---|---|---|---|---|---|
| r7_fsdiff | 0.533 | 0.533 | 0.537 | 0.536 | 0.539 | 0.534 | 0.530 | 0.526 | 0.483 | 0.539 @0.4 |
| r7_fsdiff_n0 | 0.424 | 0.411 | 0.400 | 0.387 | 0.373 | 0.363 | 0.351 | 0.309 | 0.187 | 0.424 @0.05 |
| rc_fsdiff | 0.533 | 0.535 | 0.538 | 0.531 | 0.535 | 0.536 | 0.544 | 0.543 | 0.503 | 0.544 @0.6 |
| rc_fsdiff_n0 | 0.436 | 0.425 | 0.424 | 0.413 | 0.414 | 0.409 | 0.400 | 0.360 | 0.239 | 0.436 @0.05 |
| arm_a_supervised | 0.655 | 0.659 | 0.659 | 0.651 | 0.644 | 0.630 | 0.620 | 0.600 | 0.577 | 0.659 @0.2 |

## Pixel Dice per task: at 0.5 / at the head's best threshold

| predictor (best) | consolidation / appearance | consolidation / disappearance | fluid_overload / appearance | fluid_overload / disappearance | pleural_effusion / appearance | pleural_effusion / disappearance | pneumothorax / appearance | pneumothorax / disappearance |
|---|---|---|---|---|---|---|---|---|
| r7_fsdiff (@0.1) | 0.682 / 0.685 | 0.636 / 0.653 | 0.740 / 0.732 | 0.715 / 0.740 | 0.538 / 0.587 | 0.503 / 0.567 | 0.514 / 0.572 | 0.476 / 0.543 |
| r7_fsdiff_n0 (@0.05) | 0.557 / 0.652 | 0.416 / 0.612 | 0.365 / 0.555 | 0.258 / 0.614 | 0.080 / 0.175 | 0.069 / 0.282 | 0.011 / 0.036 | 0.023 / 0.117 |
| rc_fsdiff (@0.2) | 0.685 / 0.690 | 0.655 / 0.662 | 0.756 / 0.742 | 0.740 / 0.745 | 0.561 / 0.585 | 0.495 / 0.542 | 0.535 / 0.566 | 0.510 / 0.546 |
| rc_fsdiff_n0 (@0.05) | 0.549 / 0.631 | 0.422 / 0.626 | 0.351 / 0.535 | 0.250 / 0.587 | 0.099 / 0.189 | 0.096 / 0.258 | 0.017 / 0.042 | 0.038 / 0.121 |
| arm_a_supervised (@0.4) | 0.736 / 0.741 | 0.738 / 0.745 | 0.862 / 0.865 | 0.831 / 0.830 | 0.842 / 0.842 | 0.795 / 0.798 | 0.883 / 0.880 | 0.857 / 0.862 |

![validation by threshold](val_thresholds.png)
