# Synthetic validation by score threshold

Selection manifest of run_few_shot_6_9_12_run7_wide_empty (8 pathology tasks). Heads: r7_fsdiff = fsdiff of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7_dcama = dcama of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7_memory = memory of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7e_fsdiff = fsdiff of run_few_shot_6_9_12_run7_ellipse (epoch 15); r7e_dcama = dcama of run_few_shot_6_9_12_run7_ellipse (epoch 20); r7e_memory = memory of run_few_shot_6_9_12_run7_ellipse (epoch 20)

## Pixel Dice (the selection metric) by threshold

Pooled signed Dice per task and draw (GT > 0.001, exact supports), task macro, mean over draws and over n = 1/4/16. Training selects epochs at 0.5.

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 | best |
|---|---|---|---|---|---|---|---|---|---|---|
| r7_fsdiff | 0.624 | 0.635 | 0.633 | 0.625 | 0.614 | 0.601 | 0.582 | 0.531 | 0.404 | 0.635 @0.1 |
| r7_fsdiff_n0 | 0.380 | 0.332 | 0.286 | 0.261 | 0.241 | 0.222 | 0.203 | 0.153 | 0.067 | 0.380 @0.05 |
| r7_dcama | 0.601 | 0.622 | 0.632 | 0.632 | 0.626 | 0.615 | 0.598 | 0.548 | 0.413 | 0.632 @0.2 |
| r7_memory | 0.607 | 0.621 | 0.617 | 0.605 | 0.589 | 0.567 | 0.533 | 0.466 | 0.319 | 0.621 @0.1 |
| r7e_fsdiff | 0.580 | 0.602 | 0.609 | 0.606 | 0.598 | 0.586 | 0.569 | 0.520 | 0.392 | 0.609 @0.2 |
| r7e_fsdiff_n0 | 0.431 | 0.383 | 0.329 | 0.299 | 0.278 | 0.257 | 0.229 | 0.158 | 0.057 | 0.431 @0.05 |
| r7e_dcama | 0.583 | 0.605 | 0.617 | 0.615 | 0.608 | 0.598 | 0.582 | 0.542 | 0.413 | 0.617 @0.2 |
| r7e_memory | 0.581 | 0.602 | 0.610 | 0.606 | 0.596 | 0.581 | 0.560 | 0.501 | 0.359 | 0.610 @0.2 |
| arm_a_supervised | 0.775 | 0.796 | 0.812 | 0.819 | 0.820 | 0.818 | 0.812 | 0.792 | 0.738 | 0.820 @0.4 |

## Region F1 (the ICU rule) by threshold, n = 16

Supports and references redrawn as annotation-tool ellipses; |score| > t, components > 250 px; one-to-many F1 per task, mean of the tasks.

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 | best |
|---|---|---|---|---|---|---|---|---|---|---|
| r7_fsdiff | 0.533 | 0.533 | 0.537 | 0.536 | 0.539 | 0.534 | 0.530 | 0.526 | 0.483 | 0.539 @0.4 |
| r7_fsdiff_n0 | 0.424 | 0.411 | 0.400 | 0.387 | 0.373 | 0.363 | 0.351 | 0.309 | 0.187 | 0.424 @0.05 |
| r7_dcama | 0.625 | 0.600 | 0.575 | 0.560 | 0.549 | 0.539 | 0.535 | 0.530 | 0.490 | 0.625 @0.05 |
| r7_memory | 0.586 | 0.577 | 0.565 | 0.557 | 0.554 | 0.544 | 0.537 | 0.514 | 0.417 | 0.586 @0.05 |
| r7e_fsdiff | 0.565 | 0.562 | 0.555 | 0.550 | 0.547 | 0.549 | 0.540 | 0.512 | 0.439 | 0.565 @0.05 |
| r7e_fsdiff_n0 | 0.450 | 0.434 | 0.414 | 0.393 | 0.381 | 0.366 | 0.353 | 0.282 | 0.114 | 0.450 @0.05 |
| r7e_dcama | 0.631 | 0.606 | 0.575 | 0.561 | 0.551 | 0.541 | 0.529 | 0.512 | 0.458 | 0.631 @0.05 |
| r7e_memory | 0.627 | 0.600 | 0.576 | 0.556 | 0.535 | 0.525 | 0.520 | 0.496 | 0.415 | 0.627 @0.05 |
| arm_a_supervised | 0.655 | 0.659 | 0.659 | 0.651 | 0.644 | 0.630 | 0.620 | 0.600 | 0.577 | 0.659 @0.2 |

## Pixel Dice per task: at 0.5 / at the head's best threshold

| predictor (best) | consolidation / appearance | consolidation / disappearance | fluid_overload / appearance | fluid_overload / disappearance | pleural_effusion / appearance | pleural_effusion / disappearance | pneumothorax / appearance | pneumothorax / disappearance |
|---|---|---|---|---|---|---|---|---|
| r7_fsdiff (@0.1) | 0.682 / 0.685 | 0.636 / 0.653 | 0.740 / 0.732 | 0.715 / 0.740 | 0.538 / 0.587 | 0.503 / 0.567 | 0.514 / 0.572 | 0.476 / 0.543 |
| r7_fsdiff_n0 (@0.05) | 0.557 / 0.652 | 0.416 / 0.612 | 0.365 / 0.555 | 0.258 / 0.614 | 0.080 / 0.175 | 0.069 / 0.282 | 0.011 / 0.036 | 0.023 / 0.117 |
| r7_dcama (@0.2) | 0.655 / 0.656 | 0.646 / 0.661 | 0.739 / 0.722 | 0.723 / 0.744 | 0.555 / 0.587 | 0.516 / 0.555 | 0.569 / 0.584 | 0.520 / 0.551 |
| r7_memory (@0.1) | 0.659 / 0.657 | 0.640 / 0.642 | 0.717 / 0.718 | 0.727 / 0.725 | 0.465 / 0.573 | 0.408 / 0.543 | 0.483 / 0.570 | 0.438 / 0.539 |
| r7e_fsdiff (@0.2) | 0.671 / 0.677 | 0.607 / 0.625 | 0.700 / 0.685 | 0.687 / 0.685 | 0.523 / 0.568 | 0.483 / 0.535 | 0.523 / 0.560 | 0.499 / 0.541 |
| r7e_fsdiff_n0 (@0.05) | 0.597 / 0.667 | 0.476 / 0.606 | 0.392 / 0.627 | 0.308 / 0.650 | 0.098 / 0.284 | 0.124 / 0.379 | 0.024 / 0.093 | 0.038 / 0.141 |
| r7e_dcama (@0.2) | 0.622 / 0.631 | 0.626 / 0.627 | 0.678 / 0.680 | 0.698 / 0.691 | 0.527 / 0.578 | 0.554 / 0.589 | 0.535 / 0.573 | 0.541 / 0.565 |
| r7e_memory (@0.2) | 0.651 / 0.648 | 0.615 / 0.610 | 0.676 / 0.712 | 0.686 / 0.676 | 0.471 / 0.559 | 0.483 / 0.538 | 0.554 / 0.592 | 0.511 / 0.546 |
| arm_a_supervised (@0.4) | 0.736 / 0.741 | 0.738 / 0.745 | 0.862 / 0.865 | 0.831 / 0.830 | 0.842 / 0.842 | 0.795 / 0.798 | 0.883 / 0.880 | 0.857 / 0.862 |

![validation by threshold](val_thresholds.png)
