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

## run_few_shot_6_9_12_run7_ellipse

![run_few_shot_6_9_12_run7_ellipse](run_few_shot_6_9_12_run7_ellipse.png)

| head | epochs | best val (epoch) | last val | train Dice at best / last | held-out at best / last | shuffled at best | ellipse at best | val n=1 / n=16 at best | train loss first / last |
|---|---|---|---|---|---|---|---|---|---|
| fsdiff | 20 | 0.586 (15) | 0.569 | 0.447 / 0.451 | - / - | 0.328 | 0.584 | 0.554 / 0.615 | 1.125 / 0.914 |
| memory | 20 | 0.581 (20) | 0.581 | 0.404 / 0.404 | - / - | 0.293 | 0.577 | 0.540 / 0.614 | 1.159 / 0.946 |
| dcama | 20 | 0.598 (20) | 0.598 | 0.416 / 0.416 | - / - | 0.272 | 0.588 | 0.560 / 0.629 | 1.148 / 0.942 |
| none | 20 | 0.242 (15) | 0.222 | 0.211 / 0.223 | - / - | - | - | - / - | 1.149 / 1.032 |
