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

## run_few_shot_6_9_12_combined

![run_few_shot_6_9_12_combined](run_few_shot_6_9_12_combined.png)

| head | epochs | best val (epoch) | last val | train Dice at best / last | shuffled at best | ellipse at best | val n=1 / n=16 at best | train loss first / last |
|---|---|---|---|---|---|---|---|---|
| dcama_boolean | 28 | 0.527 (15) | 0.481 | 0.324 / 0.371 | 0.267 | 0.539 | 0.509 / 0.544 | 1.105 / 0.916 |
| dcama_continuous | 28 | 0.545 (15) | 0.497 | 0.310 / 0.359 | 0.281 | 0.554 | 0.511 / 0.572 | 1.144 / 0.931 |
| dcama_mixed | 28 | 0.553 (15) | 0.480 | 0.306 / 0.366 | 0.299 | 0.550 | 0.528 / 0.578 | 1.154 / 0.935 |
| fsdiff_boolean | 28 | 0.443 (15) | 0.384 | 0.338 / 0.382 | 0.294 | 0.446 | 0.441 / 0.448 | 1.092 / 0.900 |
| fsdiff_continuous | 28 | 0.452 (12) | 0.418 | 0.311 / 0.378 | 0.301 | 0.472 | 0.451 / 0.457 | 1.165 / 0.909 |
| fsdiff_mixed | 28 | 0.462 (12) | 0.440 | 0.312 / 0.372 | 0.302 | 0.475 | 0.448 / 0.476 | 1.176 / 0.918 |
| memory_boolean | 28 | 0.474 (11) | 0.273 | 0.302 / 0.352 | 0.263 | 0.486 | 0.445 / 0.500 | 1.114 / 0.922 |
| memory_continuous | 28 | 0.461 (21) | 0.448 | 0.349 / 0.348 | 0.336 | 0.479 | 0.433 / 0.484 | 1.160 / 0.932 |
| memory_mixed | 28 | 0.496 (15) | 0.413 | 0.302 / 0.346 | 0.296 | 0.497 | 0.474 / 0.516 | 1.166 / 0.942 |
| none_boolean | 28 | 0.213 (7) | 0.179 | 0.164 / 0.235 | - | - | - / - | 1.104 / 0.981 |

## run_few_shot_6_9_12_run6_coarse_union

![run_few_shot_6_9_12_run6_coarse_union](run_few_shot_6_9_12_run6_coarse_union.png)

| head | epochs | best val (epoch) | last val | train Dice at best / last | shuffled at best | ellipse at best | val n=1 / n=16 at best | train loss first / last |
|---|---|---|---|---|---|---|---|---|
| dcama_mixed | 16 | 0.430 (12) | 0.403 | 0.291 / 0.286 | 0.318 | 0.452 | 0.427 / 0.433 | 1.195 / 1.005 |
| dcama_continuous | 16 | 0.413 (12) | 0.399 | 0.297 / 0.290 | 0.314 | 0.464 | 0.404 / 0.421 | 1.190 / 1.000 |
| memory_continuous | 16 | 0.331 (16) | 0.331 | 0.301 / 0.301 | 0.302 | 0.412 | 0.326 / 0.335 | 1.205 / 1.001 |
| none_boolean | 16 | 0.232 (15) | 0.230 | 0.245 / 0.236 | - | - | - / - | 1.136 / 1.012 |
