# Few-shot training curves

Per run and head: training loss, training Dice (pooled over the training queries), synthetic validation score with exact / shuffled / ellipse supports and per support size. Training and validation Dice measure different targets: training queries are small synthetic changes (about 2-3% of the image) with distractors, validation queries are pathology regions (about 24%), so their levels are not comparable; the shapes are (validation peak, decline while training Dice still rises, gap to shuffled supports).

![overview](overview.png)

## run_few_shot_6_9_12_run7_wide_empty

![run_few_shot_6_9_12_run7_wide_empty](run_few_shot_6_9_12_run7_wide_empty.png)

| head | epochs | best val (epoch) | last val | train Dice at best / last | held-out at best / last | shuffled at best | ellipse at best | val n=1 / n=16 at best | train loss first / last |
|---|---|---|---|---|---|---|---|---|---|
| fsdiff | 20 | 0.601 (14) | 0.573 | 0.413 / 0.433 | - / - | 0.337 | 0.614 | 0.563 / 0.633 | 1.090 / 0.901 |
| memory | 20 | 0.567 (14) | 0.556 | 0.375 / 0.384 | - / - | 0.293 | 0.566 | 0.541 / 0.588 | 1.114 / 0.936 |
| dcama | 20 | 0.615 (14) | 0.596 | 0.392 / 0.396 | - / - | 0.314 | 0.615 | 0.575 / 0.650 | 1.103 / 0.931 |
| none | 20 | 0.205 (14) | 0.196 | 0.199 / 0.210 | - / - | - | - | - / - | 1.104 / 0.999 |

## run_few_shot_6_9_12_run7_current

![run_few_shot_6_9_12_run7_current](run_few_shot_6_9_12_run7_current.png)

| head | epochs | best val (epoch) | last val | train Dice at best / last | held-out at best / last | shuffled at best | ellipse at best | val n=1 / n=16 at best | train loss first / last |
|---|---|---|---|---|---|---|---|---|---|
| fsdiff | 20 | 0.617 (15) | 0.606 | 0.434 / 0.435 | - / - | 0.354 | 0.616 | 0.577 / 0.654 | 1.102 / 0.896 |
