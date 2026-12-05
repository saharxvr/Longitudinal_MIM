# Label-convention audit of the training corpus

Config `configs/few_shot_6_9_12_run7_wide_empty.yaml`: tiers ['T1', 'T2', 'T1wide', 'T2near'], 36852 train scenes.

Rules: **density** = every pixel by its density change (run 2); **meaning** = the config's semantic families (0) by appearance / disappearance over the whole change, the others by density (runs 3-6); **meaning_all** = every family by appearance / disappearance of its own change; **pure** = meaning_all with every mission split by appearance direction (dense / lucent) and two-sided changes (shifts) never a mission. Appearance sign = timepoint mode (appear / progress +, resolve / regress -) x family direction.

Image conflict = labeled pixels whose sign differs from their density change; appearance conflict = labeled pixels whose sign differs from their change's appearance; image / appearance mixing = inside one mission, the minority share of + (and of -) labels between brightening / darkening pixels, or between appearing / disappearing changes. Weighted like the sampler (level weights, uniform over the tasks of a level, area within a task).

## Summary (sampler-weighted)

| rule | image conflict | appearance conflict | mission image mixing | mission appearance mixing | realized changes not labeled |
|---|---|---|---|---|---|
| density | 0.0% | 38.5% | 0.0% | 21.1% | 0 of 57085 |
| meaning | 0.0% | 38.5% | 0.0% | 21.1% | 0 of 57085 |
| meaning_all | 37.7% | 0.0% | 20.0% | 0.0% | 0 of 57085 |
| pure | 42.5% | 0.0% | 0.3% | 0.0% | 4210 of 57085 |

## By mission level (mean over the tasks of the level)

| rule | level | tasks | image conflict | appearance conflict | image mixing | appearance mixing |
|---|---|---|---|---|---|---|
| density | fine | 155 | 0.0% | 39.9% | 0.0% | 15.6% |
| density | family | 65 | 0.0% | 39.0% | 0.0% | 13.7% |
| density | compartment | 26 | 0.0% | 30.5% | 0.0% | 29.1% |
| density | any | 1 | 0.0% | 41.8% | 0.0% | 41.8% |
| meaning | fine | 155 | 0.0% | 39.9% | 0.0% | 15.6% |
| meaning | family | 65 | 0.0% | 39.0% | 0.0% | 13.7% |
| meaning | compartment | 26 | 0.0% | 30.5% | 0.0% | 29.1% |
| meaning | any | 1 | 0.0% | 41.8% | 0.0% | 41.8% |
| meaning_all | fine | 130 | 39.0% | 0.0% | 13.7% | 0.0% |
| meaning_all | family | 65 | 39.0% | 0.0% | 13.7% | 0.0% |
| meaning_all | compartment | 18 | 27.8% | 0.0% | 27.5% | 0.0% |
| meaning_all | any | 1 | 41.8% | 0.0% | 41.8% | 0.0% |
| pure | fine | 188 | 41.5% | 0.0% | 0.4% | 0.0% |
| pure | family | 94 | 41.5% | 0.0% | 0.4% | 0.0% |
| pure | compartment | 30 | 40.0% | 0.0% | 0.1% | 0.0% |
| pure | any | 2 | 50.0% | 0.0% | 0.1% | 0.0% |

## Per family and timepoint mode

Brighter = share of the change's area that brightens in the current image. Under **density** the appearance conflict is the share labeled against the change's appearance; under **meaning** (semantic families) the image conflict is the share labeled against the density change.

| tier | family | mode | changes | brighter | density: appearance conflict | meaning: image conflict |
|---|---|---|---|---|---|---|
| T1 | t1_cutpaste@chest_wall | appear | 321 | 15.9% | 84.1% | 0.0% |
| T1 | t1_cutpaste@chest_wall | progress | 90 | 3.3% | 96.7% | 0.0% |
| T1 | t1_cutpaste@chest_wall | regress | 127 | 85.4% | 85.4% | 0.0% |
| T1 | t1_cutpaste@chest_wall | resolve | 372 | 83.1% | 83.1% | 0.0% |
| T1 | t1_cutpaste@heart | appear | 300 | 7.9% | 92.1% | 0.0% |
| T1 | t1_cutpaste@heart | progress | 95 | 7.2% | 92.8% | 0.0% |
| T1 | t1_cutpaste@heart | regress | 106 | 93.4% | 93.4% | 0.0% |
| T1 | t1_cutpaste@heart | resolve | 375 | 94.5% | 94.5% | 0.0% |
| T1 | t1_cutpaste@lungs | appear | 338 | 94.1% | 5.9% | 0.0% |
| T1 | t1_cutpaste@lungs | progress | 126 | 93.7% | 6.3% | 0.0% |
| T1 | t1_cutpaste@lungs | regress | 124 | 4.6% | 4.6% | 0.0% |
| T1 | t1_cutpaste@lungs | resolve | 351 | 4.2% | 4.2% | 0.0% |
| T1 | t1_cutpaste@mediastinum | appear | 322 | 6.2% | 93.8% | 0.0% |
| T1 | t1_cutpaste@mediastinum | progress | 97 | 6.9% | 93.1% | 0.0% |
| T1 | t1_cutpaste@mediastinum | regress | 79 | 91.4% | 91.4% | 0.0% |
| T1 | t1_cutpaste@mediastinum | resolve | 346 | 89.1% | 89.1% | 0.0% |
| T1 | t1_cutpaste@sub_diaphragm | appear | 384 | 10.7% | 89.3% | 0.0% |
| T1 | t1_cutpaste@sub_diaphragm | progress | 111 | 16.8% | 83.2% | 0.0% |
| T1 | t1_cutpaste@sub_diaphragm | regress | 104 | 92.7% | 92.7% | 0.0% |
| T1 | t1_cutpaste@sub_diaphragm | resolve | 350 | 91.5% | 91.5% | 0.0% |
| T1 | t1_density@chest_wall | appear | 377 | 50.4% | 49.6% | 0.0% |
| T1 | t1_density@chest_wall | progress | 134 | 57.6% | 42.4% | 0.0% |
| T1 | t1_density@chest_wall | regress | 123 | 50.8% | 50.8% | 0.0% |
| T1 | t1_density@chest_wall | resolve | 382 | 52.7% | 52.7% | 0.0% |
| T1 | t1_density@heart | appear | 342 | 53.9% | 46.1% | 0.0% |
| T1 | t1_density@heart | progress | 98 | 46.4% | 53.6% | 0.0% |
| T1 | t1_density@heart | regress | 109 | 45.9% | 45.9% | 0.0% |
| T1 | t1_density@heart | resolve | 347 | 47.9% | 47.9% | 0.0% |
| T1 | t1_density@lungs | appear | 336 | 53.9% | 46.1% | 0.0% |
| T1 | t1_density@lungs | progress | 102 | 78.0% | 22.0% | 0.0% |
| T1 | t1_density@lungs | regress | 101 | 30.5% | 30.5% | 0.0% |
| T1 | t1_density@lungs | resolve | 342 | 46.9% | 46.9% | 0.0% |
| T1 | t1_density@mediastinum | appear | 375 | 47.3% | 52.7% | 0.0% |
| T1 | t1_density@mediastinum | progress | 104 | 59.9% | 40.1% | 0.0% |
| T1 | t1_density@mediastinum | regress | 90 | 56.3% | 56.3% | 0.0% |
| T1 | t1_density@mediastinum | resolve | 366 | 47.8% | 47.8% | 0.0% |
| T1 | t1_density@sub_diaphragm | appear | 384 | 51.4% | 48.6% | 0.0% |
| T1 | t1_density@sub_diaphragm | progress | 101 | 46.4% | 53.6% | 0.0% |
| T1 | t1_density@sub_diaphragm | regress | 99 | 42.0% | 42.0% | 0.0% |
| T1 | t1_density@sub_diaphragm | resolve | 389 | 47.5% | 47.5% | 0.0% |
| T1 | t1_displace@chest_wall | appear | 311 | 46.9% | 53.1% | 0.0% |
| T1 | t1_displace@chest_wall | progress | 109 | 43.2% | 56.8% | 0.0% |
| T1 | t1_displace@chest_wall | regress | 103 | 58.4% | 58.4% | 0.0% |
| T1 | t1_displace@chest_wall | resolve | 306 | 56.0% | 56.0% | 0.0% |
| T1 | t1_displace@heart | appear | 296 | 39.0% | 61.0% | 0.0% |
| T1 | t1_displace@heart | progress | 112 | 45.0% | 55.0% | 0.0% |
| T1 | t1_displace@heart | regress | 80 | 72.6% | 72.6% | 0.0% |
| T1 | t1_displace@heart | resolve | 279 | 58.0% | 58.0% | 0.0% |
| T1 | t1_displace@lungs | appear | 322 | 61.0% | 39.0% | 0.0% |
| T1 | t1_displace@lungs | progress | 92 | 56.8% | 43.2% | 0.0% |
| T1 | t1_displace@lungs | regress | 107 | 39.2% | 39.2% | 0.0% |
| T1 | t1_displace@lungs | resolve | 313 | 45.6% | 45.6% | 0.0% |
| T1 | t1_displace@mediastinum | appear | 266 | 41.0% | 59.0% | 0.0% |
| T1 | t1_displace@mediastinum | progress | 104 | 50.2% | 49.8% | 0.0% |
| T1 | t1_displace@mediastinum | regress | 96 | 49.6% | 49.6% | 0.0% |
| T1 | t1_displace@mediastinum | resolve | 293 | 53.9% | 53.9% | 0.0% |
| T1 | t1_displace@sub_diaphragm | appear | 319 | 41.3% | 58.7% | 0.0% |
| T1 | t1_displace@sub_diaphragm | progress | 112 | 38.4% | 61.6% | 0.0% |
| T1 | t1_displace@sub_diaphragm | regress | 121 | 46.3% | 46.3% | 0.0% |
| T1 | t1_displace@sub_diaphragm | resolve | 313 | 51.2% | 51.2% | 0.0% |
| T1 | t1_grow@chest_wall | appear | 356 | 99.2% | 0.8% | 0.0% |
| T1 | t1_grow@chest_wall | progress | 109 | 99.3% | 0.7% | 0.0% |
| T1 | t1_grow@chest_wall | regress | 116 | 0.5% | 0.5% | 0.0% |
| T1 | t1_grow@chest_wall | resolve | 313 | 0.8% | 0.8% | 0.0% |
| T1 | t1_grow@heart | appear | 324 | 100.0% | 0.0% | 0.0% |
| T1 | t1_grow@heart | progress | 94 | 100.0% | 0.0% | 0.0% |
| T1 | t1_grow@heart | regress | 106 | 0.0% | 0.0% | 0.0% |
| T1 | t1_grow@heart | resolve | 316 | 0.0% | 0.0% | 0.0% |
| T1 | t1_grow@lungs | appear | 315 | 1.9% | 98.1% | 0.0% |
| T1 | t1_grow@lungs | progress | 108 | 4.5% | 95.5% | 0.0% |
| T1 | t1_grow@lungs | regress | 116 | 99.0% | 99.0% | 0.0% |
| T1 | t1_grow@lungs | resolve | 347 | 98.0% | 98.0% | 0.0% |
| T1 | t1_grow@mediastinum | appear | 341 | 99.8% | 0.2% | 0.0% |
| T1 | t1_grow@mediastinum | progress | 124 | 99.7% | 0.3% | 0.0% |
| T1 | t1_grow@mediastinum | regress | 116 | 0.1% | 0.1% | 0.0% |
| T1 | t1_grow@mediastinum | resolve | 325 | 0.1% | 0.1% | 0.0% |
| T1 | t1_grow@sub_diaphragm | appear | 343 | 99.5% | 0.5% | 0.0% |
| T1 | t1_grow@sub_diaphragm | progress | 123 | 99.6% | 0.4% | 0.0% |
| T1 | t1_grow@sub_diaphragm | regress | 133 | 0.1% | 0.1% | 0.0% |
| T1 | t1_grow@sub_diaphragm | resolve | 309 | 0.9% | 0.9% | 0.0% |
| T1 | t1_replace@chest_wall | appear | 376 | 42.6% | 57.4% | 0.0% |
| T1 | t1_replace@chest_wall | progress | 106 | 42.0% | 58.0% | 0.0% |
| T1 | t1_replace@chest_wall | regress | 117 | 51.1% | 51.1% | 0.0% |
| T1 | t1_replace@chest_wall | resolve | 335 | 51.1% | 51.1% | 0.0% |
| T1 | t1_replace@heart | appear | 343 | 39.9% | 60.1% | 0.0% |
| T1 | t1_replace@heart | progress | 138 | 37.6% | 62.4% | 0.0% |
| T1 | t1_replace@heart | regress | 117 | 57.5% | 57.5% | 0.0% |
| T1 | t1_replace@heart | resolve | 340 | 60.0% | 60.0% | 0.0% |
| T1 | t1_replace@lungs | appear | 376 | 93.0% | 7.0% | 0.0% |
| T1 | t1_replace@lungs | progress | 138 | 93.9% | 6.1% | 0.0% |
| T1 | t1_replace@lungs | regress | 134 | 5.3% | 5.3% | 0.0% |
| T1 | t1_replace@lungs | resolve | 299 | 7.9% | 7.9% | 0.0% |
| T1 | t1_replace@mediastinum | appear | 374 | 37.8% | 62.2% | 0.0% |
| T1 | t1_replace@mediastinum | progress | 113 | 32.2% | 67.8% | 0.0% |
| T1 | t1_replace@mediastinum | regress | 108 | 74.3% | 74.3% | 0.0% |
| T1 | t1_replace@mediastinum | resolve | 319 | 61.7% | 61.7% | 0.0% |
| T1 | t1_replace@sub_diaphragm | appear | 359 | 45.6% | 54.4% | 0.0% |
| T1 | t1_replace@sub_diaphragm | progress | 136 | 36.4% | 63.6% | 0.0% |
| T1 | t1_replace@sub_diaphragm | regress | 108 | 65.0% | 65.0% | 0.0% |
| T1 | t1_replace@sub_diaphragm | resolve | 340 | 61.5% | 61.5% | 0.0% |
| T1 | t1_shrink@chest_wall | appear | 353 | 0.2% | 99.8% | 0.0% |
| T1 | t1_shrink@chest_wall | progress | 121 | 0.1% | 99.9% | 0.0% |
| T1 | t1_shrink@chest_wall | regress | 132 | 99.8% | 99.8% | 0.0% |
| T1 | t1_shrink@chest_wall | resolve | 354 | 99.7% | 99.7% | 0.0% |
| T1 | t1_shrink@heart | appear | 337 | 0.0% | 100.0% | 0.0% |
| T1 | t1_shrink@heart | progress | 131 | 0.0% | 100.0% | 0.0% |
| T1 | t1_shrink@heart | regress | 118 | 100.0% | 100.0% | 0.0% |
| T1 | t1_shrink@heart | resolve | 355 | 100.0% | 100.0% | 0.0% |
| T1 | t1_shrink@lungs | appear | 344 | 99.6% | 0.4% | 0.0% |
| T1 | t1_shrink@lungs | progress | 130 | 99.6% | 0.4% | 0.0% |
| T1 | t1_shrink@lungs | regress | 145 | 0.2% | 0.2% | 0.0% |
| T1 | t1_shrink@lungs | resolve | 329 | 0.7% | 0.7% | 0.0% |
| T1 | t1_shrink@mediastinum | appear | 331 | 1.6% | 98.4% | 0.0% |
| T1 | t1_shrink@mediastinum | progress | 113 | 0.4% | 99.6% | 0.0% |
| T1 | t1_shrink@mediastinum | regress | 102 | 99.0% | 99.0% | 0.0% |
| T1 | t1_shrink@mediastinum | resolve | 337 | 98.0% | 98.0% | 0.0% |
| T1 | t1_shrink@sub_diaphragm | appear | 361 | 0.4% | 99.6% | 0.0% |
| T1 | t1_shrink@sub_diaphragm | progress | 127 | 0.0% | 100.0% | 0.0% |
| T1 | t1_shrink@sub_diaphragm | regress | 133 | 100.0% | 100.0% | 0.0% |
| T1 | t1_shrink@sub_diaphragm | resolve | 350 | 99.9% | 99.9% | 0.0% |
| T1 | t1_texture@chest_wall | appear | 330 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@chest_wall | progress | 119 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@chest_wall | regress | 93 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@chest_wall | resolve | 382 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@heart | appear | 395 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@heart | progress | 121 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@heart | regress | 81 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@heart | resolve | 328 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@lungs | appear | 317 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@lungs | progress | 97 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@lungs | regress | 124 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@lungs | resolve | 321 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@mediastinum | appear | 325 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@mediastinum | progress | 93 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@mediastinum | regress | 97 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@mediastinum | resolve | 370 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@sub_diaphragm | appear | 374 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@sub_diaphragm | progress | 105 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@sub_diaphragm | regress | 85 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@sub_diaphragm | resolve | 365 | 0.0% | 0.0% | 0.0% |
| T1wide | t1w_density@lungs | appear | 404 | 54.3% | 45.7% | 0.0% |
| T1wide | t1w_density@lungs | progress | 122 | 60.4% | 39.6% | 0.0% |
| T1wide | t1w_density@lungs | regress | 146 | 50.0% | 50.0% | 0.0% |
| T1wide | t1w_density@lungs | resolve | 371 | 50.1% | 50.1% | 0.0% |
| T1wide | t1w_haze@lungs | appear | 368 | 49.2% | 50.8% | 0.0% |
| T1wide | t1w_haze@lungs | progress | 125 | 57.4% | 42.6% | 0.0% |
| T1wide | t1w_haze@lungs | regress | 141 | 55.1% | 55.1% | 0.0% |
| T1wide | t1w_haze@lungs | resolve | 413 | 51.3% | 51.3% | 0.0% |
| T1wide | t1w_texture@lungs | appear | 386 | 100.0% | 0.0% | 0.0% |
| T1wide | t1w_texture@lungs | progress | 99 | 100.0% | 0.0% | 0.0% |
| T1wide | t1w_texture@lungs | regress | 124 | 0.0% | 0.0% | 0.0% |
| T1wide | t1w_texture@lungs | resolve | 396 | 0.0% | 0.0% | 0.0% |
| T2 | bronchial_dilation | appear | 360 | 0.0% | 100.0% | 0.0% |
| T2 | bronchial_dilation | progress | 101 | 0.0% | 100.0% | 0.0% |
| T2 | bronchial_dilation | regress | 121 | 100.0% | 100.0% | 0.0% |
| T2 | bronchial_dilation | resolve | 351 | 100.0% | 100.0% | 0.0% |
| T2 | bulla | appear | 363 | 6.9% | 93.1% | 0.0% |
| T2 | bulla | progress | 145 | 6.0% | 94.0% | 0.0% |
| T2 | bulla | regress | 158 | 93.2% | 93.2% | 0.0% |
| T2 | bulla | resolve | 389 | 93.4% | 93.4% | 0.0% |
| T2 | calcified_dot | appear | 481 | 100.0% | 0.0% | 0.0% |
| T2 | calcified_dot | progress | 47 | 100.0% | 0.0% | 0.0% |
| T2 | calcified_dot | regress | 64 | 0.0% | 0.0% | 0.0% |
| T2 | calcified_dot | resolve | 480 | 0.0% | 0.0% | 0.0% |
| T2 | cavity | appear | 397 | 99.1% | 0.9% | 0.0% |
| T2 | cavity | progress | 162 | 99.2% | 0.8% | 0.0% |
| T2 | cavity | regress | 177 | 1.9% | 1.9% | 0.0% |
| T2 | cavity | resolve | 386 | 1.0% | 1.0% | 0.0% |
| T2 | chest_wall_thickening | appear | 433 | 100.0% | 0.0% | 0.0% |
| T2 | chest_wall_thickening | progress | 179 | 100.0% | 0.0% | 0.0% |
| T2 | chest_wall_thickening | regress | 143 | 0.0% | 0.0% | 0.0% |
| T2 | chest_wall_thickening | resolve | 406 | 0.0% | 0.0% | 0.0% |
| T2 | diaphragm_shift | appear | 220 | 48.6% | 0.0% | 0.0% |
| T2 | diaphragm_shift | progress | 88 | 46.6% | 0.0% | 0.0% |
| T2 | diaphragm_shift | regress | 123 | 39.7% | 0.0% | 0.0% |
| T2 | diaphragm_shift | resolve | 212 | 51.1% | 0.0% | 0.0% |
| T2 | free_air | appear | 295 | 0.0% | 100.0% | 0.0% |
| T2 | free_air | progress | 134 | 0.0% | 100.0% | 0.0% |
| T2 | free_air | regress | 91 | 100.0% | 100.0% | 0.0% |
| T2 | free_air | resolve | 257 | 100.0% | 100.0% | 0.0% |
| T2 | gastric_bubble | appear | 413 | 0.0% | 100.0% | 0.0% |
| T2 | gastric_bubble | progress | 163 | 0.0% | 100.0% | 0.0% |
| T2 | gastric_bubble | regress | 151 | 100.0% | 100.0% | 0.0% |
| T2 | gastric_bubble | resolve | 387 | 100.0% | 100.0% | 0.0% |
| T2 | heart_resize | appear | 221 | 99.6% | 0.1% | 0.0% |
| T2 | heart_resize | progress | 101 | 99.5% | 0.2% | 0.0% |
| T2 | heart_resize | regress | 89 | 0.0% | 0.0% | 0.0% |
| T2 | heart_resize | resolve | 211 | 0.7% | 0.1% | 0.0% |
| T2 | hilar_mass | appear | 390 | 99.9% | 0.1% | 0.0% |
| T2 | hilar_mass | progress | 150 | 99.9% | 0.1% | 0.0% |
| T2 | hilar_mass | regress | 154 | 0.0% | 0.0% | 0.0% |
| T2 | hilar_mass | resolve | 331 | 0.0% | 0.0% | 0.0% |
| T2 | lobar_hyperlucency | appear | 296 | 0.0% | 100.0% | 0.0% |
| T2 | lobar_hyperlucency | progress | 44 | 0.0% | 100.0% | 0.0% |
| T2 | lobar_hyperlucency | regress | 53 | 100.0% | 100.0% | 0.0% |
| T2 | lobar_hyperlucency | resolve | 335 | 100.0% | 100.0% | 0.0% |
| T2 | mediastinal_mass | appear | 333 | 99.6% | 0.4% | 0.0% |
| T2 | mediastinal_mass | progress | 155 | 99.9% | 0.1% | 0.0% |
| T2 | mediastinal_mass | regress | 153 | 0.1% | 0.1% | 0.0% |
| T2 | mediastinal_mass | resolve | 320 | 0.1% | 0.1% | 0.0% |
| T2 | mediastinal_shift | appear | 146 | 44.0% | 56.0% | 0.0% |
| T2 | mediastinal_shift | progress | 66 | 37.5% | 62.5% | 0.0% |
| T2 | mediastinal_shift | regress | 62 | 62.1% | 62.1% | 0.0% |
| T2 | mediastinal_shift | resolve | 144 | 55.0% | 55.0% | 0.0% |
| T2 | mediastinal_widening | appear | 293 | 100.0% | 0.0% | 0.0% |
| T2 | mediastinal_widening | progress | 125 | 100.0% | 0.0% | 0.0% |
| T2 | mediastinal_widening | regress | 121 | 0.0% | 0.0% | 0.0% |
| T2 | mediastinal_widening | resolve | 296 | 0.0% | 0.0% | 0.0% |
| T2 | mucus_plug | appear | 383 | 100.0% | 0.0% | 0.0% |
| T2 | mucus_plug | progress | 114 | 100.0% | 0.0% | 0.0% |
| T2 | mucus_plug | regress | 88 | 0.0% | 0.0% | 0.0% |
| T2 | mucus_plug | resolve | 372 | 0.0% | 0.0% | 0.0% |
| T2 | nodule | appear | 398 | 100.0% | 0.0% | 0.0% |
| T2 | nodule | progress | 152 | 100.0% | 0.0% | 0.0% |
| T2 | nodule | regress | 177 | 0.0% | 0.0% | 0.0% |
| T2 | nodule | resolve | 402 | 0.0% | 0.0% | 0.0% |
| T2 | pa_dilation | appear | 334 | 100.0% | 0.0% | 0.0% |
| T2 | pa_dilation | progress | 109 | 100.0% | 0.0% | 0.0% |
| T2 | pa_dilation | regress | 133 | 0.0% | 0.0% | 0.0% |
| T2 | pa_dilation | resolve | 358 | 0.0% | 0.0% | 0.0% |
| T2 | pericardial_shell | appear | 244 | 99.1% | 0.9% | 0.0% |
| T2 | pericardial_shell | progress | 87 | 99.7% | 0.3% | 0.0% |
| T2 | pericardial_shell | regress | 91 | 0.4% | 0.4% | 0.0% |
| T2 | pericardial_shell | resolve | 210 | 0.6% | 0.6% | 0.0% |
| T2 | rib_lesion | appear | 372 | 79.9% | 20.1% | 0.0% |
| T2 | rib_lesion | progress | 131 | 85.1% | 14.9% | 0.0% |
| T2 | rib_lesion | regress | 145 | 24.7% | 24.7% | 0.0% |
| T2 | rib_lesion | resolve | 416 | 21.5% | 21.5% | 0.0% |
| T2 | subcutaneous_emphysema | appear | 392 | 0.0% | 100.0% | 0.0% |
| T2 | subcutaneous_emphysema | progress | 144 | 0.0% | 100.0% | 0.0% |
| T2 | subcutaneous_emphysema | regress | 139 | 100.0% | 100.0% | 0.0% |
| T2 | subcutaneous_emphysema | resolve | 354 | 100.0% | 100.0% | 0.0% |
| T2 | tracheal_deviation | appear | 291 | 59.8% | 40.2% | 0.0% |
| T2 | tracheal_deviation | progress | 119 | 52.3% | 47.7% | 0.0% |
| T2 | tracheal_deviation | regress | 106 | 48.4% | 48.4% | 0.0% |
| T2 | tracheal_deviation | resolve | 325 | 40.0% | 40.0% | 0.0% |
| T2near | bronchial_wall_thickening | appear | 211 | 100.0% | 0.0% | 0.0% |
| T2near | bronchial_wall_thickening | progress | 39 | 100.0% | 0.0% | 0.0% |
| T2near | bronchial_wall_thickening | regress | 47 | 0.0% | 0.0% | 0.0% |
| T2near | bronchial_wall_thickening | resolve | 215 | 0.0% | 0.0% | 0.0% |
| T2near | fissural_fluid | appear | 203 | 100.0% | 0.0% | 0.0% |
| T2near | fissural_fluid | progress | 67 | 100.0% | 0.0% | 0.0% |
| T2near | fissural_fluid | regress | 63 | 0.0% | 0.0% | 0.0% |
| T2near | fissural_fluid | resolve | 227 | 0.0% | 0.0% | 0.0% |
| T2near | lobar_collapse | appear | 200 | 100.0% | 0.0% | 0.0% |
| T2near | lobar_collapse | progress | 87 | 100.0% | 0.0% | 0.0% |
| T2near | lobar_collapse | regress | 92 | 0.0% | 0.0% | 0.0% |
| T2near | lobar_collapse | resolve | 201 | 0.0% | 0.0% | 0.0% |
| T2near | pleural_thickening | appear | 246 | 99.9% | 0.1% | 0.0% |
| T2near | pleural_thickening | progress | 46 | 100.0% | 0.0% | 0.0% |
| T2near | pleural_thickening | regress | 36 | 0.0% | 0.0% | 0.0% |
| T2near | pleural_thickening | resolve | 224 | 0.1% | 0.1% | 0.0% |
| T2near | pneumomediastinum | appear | 191 | 0.0% | 100.0% | 0.0% |
| T2near | pneumomediastinum | progress | 85 | 0.0% | 100.0% | 0.0% |
| T2near | pneumomediastinum | regress | 69 | 100.0% | 100.0% | 0.0% |
| T2near | pneumomediastinum | resolve | 177 | 100.0% | 100.0% | 0.0% |
| T2near | vessel_change | appear | 203 | 89.5% | 10.5% | 0.0% |
| T2near | vessel_change | progress | 87 | 93.5% | 6.5% | 0.0% |
| T2near | vessel_change | regress | 94 | 6.4% | 6.4% | 0.0% |
| T2near | vessel_change | resolve | 220 | 8.5% | 8.5% | 0.0% |

## density: most mixed missions (weight x mixing)

| mission | sampler weight | image mixing | appearance mixing |
|---|---|---|---|
| any / None / None / None | 15.00% | 0.0% | 41.8% |
| compartment / None / sub_diaphragm / positive | 0.58% | 0.0% | 50.0% |
| compartment / None / sub_diaphragm / negative | 0.58% | 0.0% | 48.6% |
| compartment / None / lungs / mixed | 0.58% | 0.0% | 48.1% |
| compartment / None / chest_wall / mixed | 0.58% | 0.0% | 48.0% |
| compartment / None / sub_diaphragm / mixed | 0.58% | 0.0% | 47.6% |
| compartment / None / mediastinum / negative | 0.58% | 0.0% | 43.6% |
| compartment / None / mediastinum / mixed | 0.58% | 0.0% | 43.3% |
| compartment / None / lungs / positive | 0.58% | 0.0% | 42.8% |
| compartment / None / heart / mixed | 0.58% | 0.0% | 42.4% |
| compartment / None / airways / mixed | 0.58% | 0.0% | 41.2% |
| compartment / None / mediastinum / positive | 0.58% | 0.0% | 41.1% |
| compartment / None / chest_wall / negative | 0.58% | 0.0% | 39.9% |
| compartment / None / lungs / negative | 0.58% | 0.0% | 39.6% |
| compartment / None / chest_wall / positive | 0.58% | 0.0% | 38.4% |

## meaning: most mixed missions (weight x mixing)

| mission | sampler weight | image mixing | appearance mixing |
|---|---|---|---|
| any / None / None / None | 15.00% | 0.0% | 41.8% |
| compartment / None / sub_diaphragm / positive | 0.58% | 0.0% | 50.0% |
| compartment / None / sub_diaphragm / negative | 0.58% | 0.0% | 48.6% |
| compartment / None / lungs / mixed | 0.58% | 0.0% | 48.1% |
| compartment / None / chest_wall / mixed | 0.58% | 0.0% | 48.0% |
| compartment / None / sub_diaphragm / mixed | 0.58% | 0.0% | 47.6% |
| compartment / None / mediastinum / negative | 0.58% | 0.0% | 43.6% |
| compartment / None / mediastinum / mixed | 0.58% | 0.0% | 43.3% |
| compartment / None / lungs / positive | 0.58% | 0.0% | 42.8% |
| compartment / None / heart / mixed | 0.58% | 0.0% | 42.4% |
| compartment / None / airways / mixed | 0.58% | 0.0% | 41.2% |
| compartment / None / mediastinum / positive | 0.58% | 0.0% | 41.1% |
| compartment / None / chest_wall / negative | 0.58% | 0.0% | 39.9% |
| compartment / None / lungs / negative | 0.58% | 0.0% | 39.6% |
| compartment / None / chest_wall / positive | 0.58% | 0.0% | 38.4% |

## meaning_all: most mixed missions (weight x mixing)

| mission | sampler weight | image mixing | appearance mixing |
|---|---|---|---|
| any / None / None / None | 15.00% | 41.8% | 0.0% |
| compartment / None / mediastinum / positive | 0.83% | 49.9% | 0.0% |
| compartment / None / sub_diaphragm / negative | 0.83% | 49.1% | 0.0% |
| compartment / None / mediastinum / negative | 0.83% | 48.2% | 0.0% |
| compartment / None / sub_diaphragm / positive | 0.83% | 47.6% | 0.0% |
| compartment / None / lungs / negative | 0.83% | 43.1% | 0.0% |
| compartment / None / chest_wall / positive | 0.83% | 40.0% | 0.0% |
| compartment / None / chest_wall / negative | 0.83% | 39.8% | 0.0% |
| compartment / None / lungs / positive | 0.83% | 39.6% | 0.0% |
| compartment / None / airways / positive | 0.83% | 36.8% | 0.0% |
| compartment / None / airways / negative | 0.83% | 36.2% | 0.0% |
| compartment / None / heart / negative | 0.83% | 33.6% | 0.0% |
| compartment / None / heart / positive | 0.83% | 31.1% | 0.0% |
| family / t1_density@mediastinum / None / None | 0.38% | 49.2% | 0.0% |
| family / t1w_haze@lungs / None / None | 0.38% | 48.5% | 0.0% |

## pure: most mixed missions (weight x mixing)

| mission | sampler weight | image mixing | appearance mixing |
|---|---|---|---|
| fine / t1_grow@lungs / None / negative / dense | 0.24% | 4.7% | 0.0% |
| fine / t1_displace@chest_wall / None / negative / dense | 0.24% | 3.6% | 0.0% |
| family / t1_displace@chest_wall / None / None / dense | 0.27% | 3.2% | 0.0% |
| family / t1_displace@lungs / None / None / lucent | 0.27% | 3.2% | 0.0% |
| fine / t1_displace@lungs / None / positive / lucent | 0.24% | 3.4% | 0.0% |
| family / t1_grow@lungs / None / None / dense | 0.27% | 3.0% | 0.0% |
| fine / t1_cutpaste@lungs / None / positive / lucent | 0.24% | 3.3% | 0.0% |
| fine / t1_displace@chest_wall / None / positive / dense | 0.24% | 3.0% | 0.0% |
| fine / t1_displace@lungs / None / negative / dense | 0.24% | 3.0% | 0.0% |
| fine / t1_displace@mediastinum / None / negative / lucent | 0.24% | 2.9% | 0.0% |
| family / t1_cutpaste@lungs / None / None / lucent | 0.27% | 2.6% | 0.0% |
| family / t1_displace@mediastinum / None / None / lucent | 0.27% | 2.6% | 0.0% |
| fine / t1_displace@lungs / None / negative / lucent | 0.24% | 2.9% | 0.0% |
| family / t1_displace@lungs / None / None / dense | 0.27% | 2.6% | 0.0% |
| fine / t1_displace@sub_diaphragm / None / positive / lucent | 0.24% | 2.8% | 0.0% |
