# Few-shot training curves

Per run and head: training loss, training Dice (pooled over the training queries), synthetic validation score with exact / shuffled / ellipse supports and per support size. Training and validation Dice measure different targets: training queries are small synthetic changes (about 2-3% of the image) with distractors, validation queries are pathology regions (about 24%), so their levels are not comparable; the shapes are (validation peak, decline while training Dice still rises, gap to shuffled supports).

![overview](overview.png)

## run_few_shot_6_9_12

![run_few_shot_6_9_12](run_few_shot_6_9_12.png)

| head | epochs | best val (epoch) | last val | train Dice at best / last | shuffled at best | ellipse at best | val n=1 / n=16 at best | train loss first / last |
|---|---|---|---|---|---|---|---|---|
| fsdiff | 28 | 0.485 (22) | 0.452 | 0.401 / 0.413 | 0.377 | 0.498 | 0.470 / 0.502 | 1.088 / 0.873 |
| dcama | 28 | 0.484 (12) | 0.439 | 0.319 / 0.390 | 0.327 | 0.498 | 0.457 / 0.507 | 1.104 / 0.895 |
| memory | 28 | 0.493 (16) | 0.443 | 0.335 / 0.376 | 0.353 | 0.492 | 0.482 / 0.505 | 1.113 / 0.907 |
| panet | 28 | 0.263 (18) | 0.244 | 0.294 / 0.322 | 0.140 | 0.268 | 0.244 / 0.280 | 1.335 / 1.015 |
| alpnet | 28 | 0.380 (25) | 0.369 | 0.377 / 0.364 | 0.273 | 0.418 | 0.381 / 0.388 | 1.084 / 0.885 |
| tasktoken | 28 | 0.368 (6) | 0.329 | 0.202 / 0.385 | 0.240 | 0.382 | 0.358 / 0.371 | 1.107 / 0.892 |
| universeg | 28 | 0.409 (18) | 0.390 | 0.306 / 0.340 | 0.265 | 0.418 | 0.308 / 0.481 | 1.102 / 0.917 |
| none | 28 | 0.200 (14) | 0.196 | 0.210 / 0.243 | - | - | - / - | 1.103 / 0.965 |

## run_few_shot_6_9_12_run7_wide_empty

![run_few_shot_6_9_12_run7_wide_empty](run_few_shot_6_9_12_run7_wide_empty.png)

| head | epochs | best val (epoch) | last val | train Dice at best / last | shuffled at best | ellipse at best | val n=1 / n=16 at best | train loss first / last |
|---|---|---|---|---|---|---|---|---|
| fsdiff | 20 | 0.601 (14) | 0.573 | 0.413 / 0.433 | 0.337 | 0.614 | 0.563 / 0.633 | 1.090 / 0.901 |
| memory | 20 | 0.567 (14) | 0.556 | 0.375 / 0.384 | 0.293 | 0.566 | 0.541 / 0.588 | 1.114 / 0.936 |
| dcama | 20 | 0.615 (14) | 0.596 | 0.392 / 0.396 | 0.314 | 0.615 | 0.575 / 0.650 | 1.103 / 0.931 |
| none | 20 | 0.205 (14) | 0.196 | 0.199 / 0.210 | - | - | - / - | 1.104 / 0.999 |
