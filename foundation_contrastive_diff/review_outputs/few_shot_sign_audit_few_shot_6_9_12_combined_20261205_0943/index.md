# Label-convention audit of the training corpus

Config `configs/few_shot_6_9_12_combined.yaml`: tiers ['T1', 'T2'], 29552 train scenes.

Rules: **density** = every pixel by its density change (run 2); **meaning** = the config's semantic families (21) by appearance / disappearance over the whole change, the others by density (runs 3-6); **meaning_all** = every family by appearance / disappearance of its own change; **pure** = meaning_all with every mission split by appearance direction (dense / lucent) and two-sided changes (shifts) never a mission. Appearance sign = timepoint mode (appear / progress +, resolve / regress -) x family direction.

Image conflict = labeled pixels whose sign differs from their density change; appearance conflict = labeled pixels whose sign differs from their change's appearance; image / appearance mixing = inside one mission, the minority share of + (and of -) labels between brightening / darkening pixels, or between appearing / disappearing changes. Weighted like the sampler (level weights, uniform over the tasks of a level, area within a task).

## Summary (sampler-weighted)

| rule | image conflict | appearance conflict | mission image mixing | mission appearance mixing | realized changes not labeled |
|---|---|---|---|---|---|
| density | 0.0% | 42.0% | 0.0% | 23.0% | 0 of 44763 |
| meaning | 14.0% | 28.7% | 7.2% | 16.4% | 0 of 44763 |
| meaning_all | 41.5% | 0.0% | 22.0% | 0.0% | 0 of 44763 |
| pure | 44.3% | 0.0% | 0.3% | 0.0% | 3912 of 44763 |

## By mission level (mean over the tasks of the level)

| rule | level | tasks | image conflict | appearance conflict | image mixing | appearance mixing |
|---|---|---|---|---|---|---|
| density | fine | 136 | 0.0% | 42.4% | 0.0% | 16.1% |
| density | family | 56 | 0.0% | 41.6% | 0.0% | 14.1% |
| density | compartment | 21 | 0.0% | 38.5% | 0.0% | 36.2% |
| density | any | 1 | 0.0% | 45.1% | 0.0% | 45.1% |
| meaning | fine | 131 | 10.9% | 32.1% | 1.7% | 14.6% |
| meaning | family | 56 | 12.7% | 28.8% | 2.0% | 12.0% |
| meaning | compartment | 19 | 15.4% | 25.8% | 15.4% | 24.1% |
| meaning | any | 1 | 23.9% | 21.2% | 23.9% | 21.2% |
| meaning_all | fine | 112 | 41.6% | 0.0% | 14.0% | 0.0% |
| meaning_all | family | 56 | 41.6% | 0.0% | 14.0% | 0.0% |
| meaning_all | compartment | 14 | 37.5% | 0.0% | 36.2% | 0.0% |
| meaning_all | any | 1 | 45.1% | 0.0% | 45.1% | 0.0% |
| pure | fine | 164 | 42.7% | 0.0% | 0.5% | 0.0% |
| pure | family | 82 | 42.7% | 0.0% | 0.5% | 0.0% |
| pure | compartment | 26 | 46.1% | 0.0% | 0.1% | 0.0% |
| pure | any | 2 | 50.0% | 0.0% | 0.1% | 0.0% |

## Per family and timepoint mode

Brighter = share of the change's area that brightens in the current image. Under **density** the appearance conflict is the share labeled against the change's appearance; under **meaning** (semantic families) the image conflict is the share labeled against the density change.

| tier | family | mode | changes | brighter | density: appearance conflict | meaning: image conflict |
|---|---|---|---|---|---|---|
| T1 | t1_cutpaste@chest_wall | appear | 278 | 16.1% | 83.9% | 0.0% |
| T1 | t1_cutpaste@chest_wall | progress | 84 | 3.4% | 96.6% | 0.0% |
| T1 | t1_cutpaste@chest_wall | regress | 119 | 84.7% | 84.7% | 0.0% |
| T1 | t1_cutpaste@chest_wall | resolve | 344 | 82.5% | 82.5% | 0.0% |
| T1 | t1_cutpaste@heart | appear | 268 | 7.3% | 92.7% | 0.0% |
| T1 | t1_cutpaste@heart | progress | 86 | 5.8% | 94.2% | 0.0% |
| T1 | t1_cutpaste@heart | regress | 92 | 94.7% | 94.7% | 0.0% |
| T1 | t1_cutpaste@heart | resolve | 328 | 93.9% | 93.9% | 0.0% |
| T1 | t1_cutpaste@lungs | appear | 301 | 94.6% | 5.4% | 0.0% |
| T1 | t1_cutpaste@lungs | progress | 111 | 93.9% | 6.1% | 0.0% |
| T1 | t1_cutpaste@lungs | regress | 114 | 4.3% | 4.3% | 0.0% |
| T1 | t1_cutpaste@lungs | resolve | 311 | 4.1% | 4.1% | 0.0% |
| T1 | t1_cutpaste@mediastinum | appear | 283 | 6.6% | 93.4% | 0.0% |
| T1 | t1_cutpaste@mediastinum | progress | 86 | 6.5% | 93.5% | 0.0% |
| T1 | t1_cutpaste@mediastinum | regress | 68 | 90.6% | 90.6% | 0.0% |
| T1 | t1_cutpaste@mediastinum | resolve | 309 | 88.2% | 88.2% | 0.0% |
| T1 | t1_cutpaste@sub_diaphragm | appear | 336 | 9.8% | 90.2% | 0.0% |
| T1 | t1_cutpaste@sub_diaphragm | progress | 95 | 16.9% | 83.1% | 0.0% |
| T1 | t1_cutpaste@sub_diaphragm | regress | 92 | 93.1% | 93.1% | 0.0% |
| T1 | t1_cutpaste@sub_diaphragm | resolve | 305 | 91.7% | 91.7% | 0.0% |
| T1 | t1_density@chest_wall | appear | 328 | 51.7% | 48.3% | 0.0% |
| T1 | t1_density@chest_wall | progress | 120 | 57.4% | 42.6% | 0.0% |
| T1 | t1_density@chest_wall | regress | 106 | 50.2% | 50.2% | 0.0% |
| T1 | t1_density@chest_wall | resolve | 342 | 52.5% | 52.5% | 0.0% |
| T1 | t1_density@heart | appear | 300 | 53.3% | 46.7% | 0.0% |
| T1 | t1_density@heart | progress | 84 | 44.8% | 55.2% | 0.0% |
| T1 | t1_density@heart | regress | 91 | 44.1% | 44.1% | 0.0% |
| T1 | t1_density@heart | resolve | 292 | 45.8% | 45.8% | 0.0% |
| T1 | t1_density@lungs | appear | 297 | 54.8% | 45.2% | 0.0% |
| T1 | t1_density@lungs | progress | 94 | 78.6% | 21.4% | 0.0% |
| T1 | t1_density@lungs | regress | 93 | 34.2% | 34.2% | 0.0% |
| T1 | t1_density@lungs | resolve | 307 | 48.4% | 48.4% | 0.0% |
| T1 | t1_density@mediastinum | appear | 334 | 48.7% | 51.3% | 0.0% |
| T1 | t1_density@mediastinum | progress | 96 | 58.4% | 41.6% | 0.0% |
| T1 | t1_density@mediastinum | regress | 77 | 58.3% | 58.3% | 0.0% |
| T1 | t1_density@mediastinum | resolve | 316 | 48.2% | 48.2% | 0.0% |
| T1 | t1_density@sub_diaphragm | appear | 323 | 51.4% | 48.6% | 0.0% |
| T1 | t1_density@sub_diaphragm | progress | 90 | 46.1% | 53.9% | 0.0% |
| T1 | t1_density@sub_diaphragm | regress | 88 | 43.2% | 43.2% | 0.0% |
| T1 | t1_density@sub_diaphragm | resolve | 336 | 47.2% | 47.2% | 0.0% |
| T1 | t1_displace@chest_wall | appear | 283 | 44.8% | 55.2% | 0.0% |
| T1 | t1_displace@chest_wall | progress | 96 | 42.2% | 57.8% | 0.0% |
| T1 | t1_displace@chest_wall | regress | 93 | 58.7% | 58.7% | 0.0% |
| T1 | t1_displace@chest_wall | resolve | 285 | 56.8% | 56.8% | 0.0% |
| T1 | t1_displace@heart | appear | 269 | 39.1% | 60.9% | 0.0% |
| T1 | t1_displace@heart | progress | 104 | 43.5% | 56.5% | 0.0% |
| T1 | t1_displace@heart | regress | 75 | 72.3% | 72.3% | 0.0% |
| T1 | t1_displace@heart | resolve | 244 | 58.5% | 58.5% | 0.0% |
| T1 | t1_displace@lungs | appear | 298 | 60.5% | 39.5% | 0.0% |
| T1 | t1_displace@lungs | progress | 85 | 59.0% | 41.0% | 0.0% |
| T1 | t1_displace@lungs | regress | 94 | 36.6% | 36.6% | 0.0% |
| T1 | t1_displace@lungs | resolve | 280 | 45.8% | 45.8% | 0.0% |
| T1 | t1_displace@mediastinum | appear | 243 | 42.2% | 57.8% | 0.0% |
| T1 | t1_displace@mediastinum | progress | 97 | 50.3% | 49.7% | 0.0% |
| T1 | t1_displace@mediastinum | regress | 88 | 49.8% | 49.8% | 0.0% |
| T1 | t1_displace@mediastinum | resolve | 271 | 54.5% | 54.5% | 0.0% |
| T1 | t1_displace@sub_diaphragm | appear | 285 | 40.8% | 59.2% | 0.0% |
| T1 | t1_displace@sub_diaphragm | progress | 101 | 38.1% | 61.9% | 0.0% |
| T1 | t1_displace@sub_diaphragm | regress | 106 | 47.8% | 47.8% | 0.0% |
| T1 | t1_displace@sub_diaphragm | resolve | 277 | 51.4% | 51.4% | 0.0% |
| T1 | t1_grow@chest_wall | appear | 316 | 99.1% | 0.9% | 0.0% |
| T1 | t1_grow@chest_wall | progress | 99 | 99.2% | 0.8% | 0.0% |
| T1 | t1_grow@chest_wall | regress | 104 | 0.5% | 0.5% | 0.0% |
| T1 | t1_grow@chest_wall | resolve | 277 | 0.8% | 0.8% | 0.0% |
| T1 | t1_grow@heart | appear | 284 | 100.0% | 0.0% | 0.0% |
| T1 | t1_grow@heart | progress | 83 | 100.0% | 0.0% | 0.0% |
| T1 | t1_grow@heart | regress | 97 | 0.0% | 0.0% | 0.0% |
| T1 | t1_grow@heart | resolve | 280 | 0.0% | 0.0% | 0.0% |
| T1 | t1_grow@lungs | appear | 284 | 2.0% | 98.0% | 0.0% |
| T1 | t1_grow@lungs | progress | 90 | 4.0% | 96.0% | 0.0% |
| T1 | t1_grow@lungs | regress | 102 | 99.8% | 99.8% | 0.0% |
| T1 | t1_grow@lungs | resolve | 306 | 97.8% | 97.8% | 0.0% |
| T1 | t1_grow@mediastinum | appear | 306 | 99.8% | 0.2% | 0.0% |
| T1 | t1_grow@mediastinum | progress | 115 | 99.8% | 0.2% | 0.0% |
| T1 | t1_grow@mediastinum | regress | 103 | 0.2% | 0.2% | 0.0% |
| T1 | t1_grow@mediastinum | resolve | 286 | 0.1% | 0.1% | 0.0% |
| T1 | t1_grow@sub_diaphragm | appear | 302 | 99.4% | 0.6% | 0.0% |
| T1 | t1_grow@sub_diaphragm | progress | 103 | 99.5% | 0.5% | 0.0% |
| T1 | t1_grow@sub_diaphragm | regress | 118 | 0.1% | 0.1% | 0.0% |
| T1 | t1_grow@sub_diaphragm | resolve | 264 | 1.0% | 1.0% | 0.0% |
| T1 | t1_replace@chest_wall | appear | 327 | 43.2% | 56.8% | 0.0% |
| T1 | t1_replace@chest_wall | progress | 85 | 44.1% | 55.9% | 0.0% |
| T1 | t1_replace@chest_wall | regress | 104 | 50.9% | 50.9% | 0.0% |
| T1 | t1_replace@chest_wall | resolve | 294 | 50.6% | 50.6% | 0.0% |
| T1 | t1_replace@heart | appear | 293 | 39.5% | 60.5% | 0.0% |
| T1 | t1_replace@heart | progress | 119 | 36.6% | 63.4% | 0.0% |
| T1 | t1_replace@heart | regress | 107 | 58.7% | 58.7% | 0.0% |
| T1 | t1_replace@heart | resolve | 300 | 58.1% | 58.1% | 0.0% |
| T1 | t1_replace@lungs | appear | 342 | 92.4% | 7.6% | 0.0% |
| T1 | t1_replace@lungs | progress | 121 | 93.8% | 6.2% | 0.0% |
| T1 | t1_replace@lungs | regress | 122 | 3.9% | 3.9% | 0.0% |
| T1 | t1_replace@lungs | resolve | 280 | 8.1% | 8.1% | 0.0% |
| T1 | t1_replace@mediastinum | appear | 325 | 37.5% | 62.5% | 0.0% |
| T1 | t1_replace@mediastinum | progress | 108 | 31.2% | 68.8% | 0.0% |
| T1 | t1_replace@mediastinum | regress | 90 | 76.3% | 76.3% | 0.0% |
| T1 | t1_replace@mediastinum | resolve | 285 | 62.5% | 62.5% | 0.0% |
| T1 | t1_replace@sub_diaphragm | appear | 312 | 45.1% | 54.9% | 0.0% |
| T1 | t1_replace@sub_diaphragm | progress | 118 | 36.1% | 63.9% | 0.0% |
| T1 | t1_replace@sub_diaphragm | regress | 90 | 66.4% | 66.4% | 0.0% |
| T1 | t1_replace@sub_diaphragm | resolve | 296 | 61.4% | 61.4% | 0.0% |
| T1 | t1_shrink@chest_wall | appear | 303 | 0.2% | 99.8% | 0.0% |
| T1 | t1_shrink@chest_wall | progress | 107 | 0.2% | 99.8% | 0.0% |
| T1 | t1_shrink@chest_wall | regress | 110 | 99.8% | 99.8% | 0.0% |
| T1 | t1_shrink@chest_wall | resolve | 307 | 99.7% | 99.7% | 0.0% |
| T1 | t1_shrink@heart | appear | 295 | 0.0% | 100.0% | 0.0% |
| T1 | t1_shrink@heart | progress | 113 | 0.0% | 100.0% | 0.0% |
| T1 | t1_shrink@heart | regress | 108 | 100.0% | 100.0% | 0.0% |
| T1 | t1_shrink@heart | resolve | 310 | 100.0% | 100.0% | 0.0% |
| T1 | t1_shrink@lungs | appear | 304 | 99.5% | 0.5% | 0.0% |
| T1 | t1_shrink@lungs | progress | 104 | 99.5% | 0.5% | 0.0% |
| T1 | t1_shrink@lungs | regress | 131 | 0.2% | 0.2% | 0.0% |
| T1 | t1_shrink@lungs | resolve | 291 | 0.7% | 0.7% | 0.0% |
| T1 | t1_shrink@mediastinum | appear | 289 | 1.8% | 98.2% | 0.0% |
| T1 | t1_shrink@mediastinum | progress | 102 | 0.3% | 99.7% | 0.0% |
| T1 | t1_shrink@mediastinum | regress | 85 | 99.0% | 99.0% | 0.0% |
| T1 | t1_shrink@mediastinum | resolve | 315 | 98.3% | 98.3% | 0.0% |
| T1 | t1_shrink@sub_diaphragm | appear | 318 | 0.4% | 99.6% | 0.0% |
| T1 | t1_shrink@sub_diaphragm | progress | 108 | 0.0% | 100.0% | 0.0% |
| T1 | t1_shrink@sub_diaphragm | regress | 114 | 100.0% | 100.0% | 0.0% |
| T1 | t1_shrink@sub_diaphragm | resolve | 311 | 99.8% | 99.8% | 0.0% |
| T1 | t1_texture@chest_wall | appear | 300 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@chest_wall | progress | 103 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@chest_wall | regress | 80 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@chest_wall | resolve | 330 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@heart | appear | 337 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@heart | progress | 108 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@heart | regress | 71 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@heart | resolve | 294 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@lungs | appear | 292 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@lungs | progress | 90 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@lungs | regress | 116 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@lungs | resolve | 286 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@mediastinum | appear | 285 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@mediastinum | progress | 84 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@mediastinum | regress | 85 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@mediastinum | resolve | 328 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@sub_diaphragm | appear | 330 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@sub_diaphragm | progress | 93 | 100.0% | 0.0% | 0.0% |
| T1 | t1_texture@sub_diaphragm | regress | 71 | 0.0% | 0.0% | 0.0% |
| T1 | t1_texture@sub_diaphragm | resolve | 310 | 0.0% | 0.0% | 0.0% |
| T2 | bronchial_dilation | appear | 321 | 0.0% | 100.0% | 100.0% |
| T2 | bronchial_dilation | progress | 95 | 0.0% | 100.0% | 100.0% |
| T2 | bronchial_dilation | regress | 109 | 100.0% | 100.0% | 100.0% |
| T2 | bronchial_dilation | resolve | 306 | 100.0% | 100.0% | 100.0% |
| T2 | bulla | appear | 318 | 7.1% | 92.9% | 92.9% |
| T2 | bulla | progress | 125 | 6.2% | 93.8% | 93.8% |
| T2 | bulla | regress | 139 | 92.8% | 92.8% | 92.8% |
| T2 | bulla | resolve | 331 | 93.0% | 93.0% | 93.0% |
| T2 | calcified_dot | appear | 411 | 100.0% | 0.0% | 0.0% |
| T2 | calcified_dot | progress | 34 | 100.0% | 0.0% | 0.0% |
| T2 | calcified_dot | regress | 53 | 0.0% | 0.0% | 0.0% |
| T2 | calcified_dot | resolve | 410 | 0.0% | 0.0% | 0.0% |
| T2 | cavity | appear | 332 | 99.3% | 0.7% | 0.7% |
| T2 | cavity | progress | 140 | 99.0% | 1.0% | 1.0% |
| T2 | cavity | regress | 151 | 2.2% | 2.2% | 2.2% |
| T2 | cavity | resolve | 332 | 1.1% | 1.1% | 1.1% |
| T2 | chest_wall_thickening | appear | 355 | 100.0% | 0.0% | 0.0% |
| T2 | chest_wall_thickening | progress | 148 | 100.0% | 0.0% | 0.0% |
| T2 | chest_wall_thickening | regress | 112 | 0.0% | 0.0% | 0.0% |
| T2 | chest_wall_thickening | resolve | 344 | 0.0% | 0.0% | 0.0% |
| T2 | diaphragm_shift | appear | 196 | 46.9% | 0.0% | 0.0% |
| T2 | diaphragm_shift | progress | 78 | 47.5% | 0.0% | 0.0% |
| T2 | diaphragm_shift | regress | 113 | 40.4% | 0.0% | 0.0% |
| T2 | diaphragm_shift | resolve | 196 | 51.6% | 0.0% | 0.0% |
| T2 | free_air | appear | 268 | 0.0% | 100.0% | 100.0% |
| T2 | free_air | progress | 118 | 0.0% | 100.0% | 100.0% |
| T2 | free_air | regress | 86 | 100.0% | 100.0% | 100.0% |
| T2 | free_air | resolve | 229 | 100.0% | 100.0% | 100.0% |
| T2 | gastric_bubble | appear | 344 | 0.0% | 100.0% | 100.0% |
| T2 | gastric_bubble | progress | 141 | 0.0% | 100.0% | 100.0% |
| T2 | gastric_bubble | regress | 125 | 100.0% | 100.0% | 100.0% |
| T2 | gastric_bubble | resolve | 320 | 100.0% | 100.0% | 100.0% |
| T2 | heart_resize | appear | 213 | 99.8% | 0.1% | 0.1% |
| T2 | heart_resize | progress | 98 | 99.5% | 0.2% | 0.2% |
| T2 | heart_resize | regress | 87 | 0.0% | 0.0% | 0.0% |
| T2 | heart_resize | resolve | 195 | 0.7% | 0.1% | 0.1% |
| T2 | hilar_mass | appear | 324 | 99.9% | 0.1% | 0.1% |
| T2 | hilar_mass | progress | 128 | 99.8% | 0.2% | 0.2% |
| T2 | hilar_mass | regress | 130 | 0.0% | 0.0% | 0.0% |
| T2 | hilar_mass | resolve | 283 | 0.0% | 0.0% | 0.0% |
| T2 | lobar_hyperlucency | appear | 276 | 0.0% | 100.0% | 100.0% |
| T2 | lobar_hyperlucency | progress | 43 | 0.0% | 100.0% | 100.0% |
| T2 | lobar_hyperlucency | regress | 51 | 100.0% | 100.0% | 100.0% |
| T2 | lobar_hyperlucency | resolve | 307 | 100.0% | 100.0% | 100.0% |
| T2 | mediastinal_mass | appear | 299 | 99.6% | 0.4% | 0.4% |
| T2 | mediastinal_mass | progress | 140 | 100.0% | 0.0% | 0.0% |
| T2 | mediastinal_mass | regress | 131 | 0.0% | 0.0% | 0.0% |
| T2 | mediastinal_mass | resolve | 288 | 0.1% | 0.1% | 0.1% |
| T2 | mediastinal_shift | appear | 142 | 44.0% | 56.0% | 56.0% |
| T2 | mediastinal_shift | progress | 66 | 37.5% | 62.5% | 62.5% |
| T2 | mediastinal_shift | regress | 61 | 62.0% | 62.0% | 62.0% |
| T2 | mediastinal_shift | resolve | 144 | 55.0% | 55.0% | 55.0% |
| T2 | mediastinal_widening | appear | 265 | 100.0% | 0.0% | 0.0% |
| T2 | mediastinal_widening | progress | 117 | 100.0% | 0.0% | 0.0% |
| T2 | mediastinal_widening | regress | 112 | 0.0% | 0.0% | 0.0% |
| T2 | mediastinal_widening | resolve | 278 | 0.0% | 0.0% | 0.0% |
| T2 | mucus_plug | appear | 336 | 100.0% | 0.0% | 0.0% |
| T2 | mucus_plug | progress | 99 | 100.0% | 0.0% | 0.0% |
| T2 | mucus_plug | regress | 76 | 0.0% | 0.0% | 0.0% |
| T2 | mucus_plug | resolve | 332 | 0.0% | 0.0% | 0.0% |
| T2 | nodule | appear | 348 | 100.0% | 0.0% | 0.0% |
| T2 | nodule | progress | 132 | 100.0% | 0.0% | 0.0% |
| T2 | nodule | regress | 158 | 0.0% | 0.0% | 0.0% |
| T2 | nodule | resolve | 338 | 0.0% | 0.0% | 0.0% |
| T2 | pa_dilation | appear | 299 | 100.0% | 0.0% | 0.0% |
| T2 | pa_dilation | progress | 94 | 100.0% | 0.0% | 0.0% |
| T2 | pa_dilation | regress | 119 | 0.0% | 0.0% | 0.0% |
| T2 | pa_dilation | resolve | 315 | 0.0% | 0.0% | 0.0% |
| T2 | pericardial_shell | appear | 234 | 99.1% | 0.9% | 0.9% |
| T2 | pericardial_shell | progress | 86 | 99.7% | 0.3% | 0.3% |
| T2 | pericardial_shell | regress | 87 | 0.4% | 0.4% | 0.4% |
| T2 | pericardial_shell | resolve | 201 | 0.6% | 0.6% | 0.6% |
| T2 | rib_lesion | appear | 323 | 80.0% | 20.0% | 20.0% |
| T2 | rib_lesion | progress | 112 | 84.8% | 15.2% | 15.2% |
| T2 | rib_lesion | regress | 126 | 24.7% | 24.7% | 24.7% |
| T2 | rib_lesion | resolve | 353 | 21.0% | 21.0% | 21.0% |
| T2 | subcutaneous_emphysema | appear | 351 | 0.0% | 100.0% | 100.0% |
| T2 | subcutaneous_emphysema | progress | 122 | 0.0% | 100.0% | 100.0% |
| T2 | subcutaneous_emphysema | regress | 113 | 100.0% | 100.0% | 100.0% |
| T2 | subcutaneous_emphysema | resolve | 294 | 100.0% | 100.0% | 100.0% |
| T2 | tracheal_deviation | appear | 283 | 59.8% | 40.2% | 40.2% |
| T2 | tracheal_deviation | progress | 115 | 52.4% | 47.6% | 47.6% |
| T2 | tracheal_deviation | regress | 103 | 48.3% | 48.3% | 48.3% |
| T2 | tracheal_deviation | resolve | 303 | 40.0% | 40.0% | 40.0% |

## density: most mixed missions (weight x mixing)

| mission | sampler weight | image mixing | appearance mixing |
|---|---|---|---|
| any / None / None / None | 15.00% | 0.0% | 45.1% |
| compartment / None / sub_diaphragm / positive | 0.71% | 0.0% | 49.9% |
| compartment / None / sub_diaphragm / negative | 0.71% | 0.0% | 48.5% |
| compartment / None / lungs / mixed | 0.71% | 0.0% | 47.7% |
| compartment / None / lungs / negative | 0.71% | 0.0% | 47.7% |
| compartment / None / sub_diaphragm / mixed | 0.71% | 0.0% | 47.2% |
| compartment / None / chest_wall / mixed | 0.71% | 0.0% | 47.1% |
| compartment / None / lungs / positive | 0.71% | 0.0% | 45.8% |
| compartment / None / mediastinum / mixed | 0.71% | 0.0% | 43.4% |
| compartment / None / heart / mixed | 0.71% | 0.0% | 43.0% |
| compartment / None / airways / mixed | 0.71% | 0.0% | 41.3% |
| compartment / None / chest_wall / negative | 0.71% | 0.0% | 39.8% |
| compartment / None / mediastinum / negative | 0.71% | 0.0% | 39.1% |
| compartment / None / chest_wall / positive | 0.71% | 0.0% | 39.0% |
| compartment / None / mediastinum / positive | 0.71% | 0.0% | 36.7% |

## meaning: most mixed missions (weight x mixing)

| mission | sampler weight | image mixing | appearance mixing |
|---|---|---|---|
| any / None / None / None | 15.00% | 23.9% | 21.2% |
| compartment / None / sub_diaphragm / mixed | 0.79% | 0.0% | 47.2% |
| compartment / None / chest_wall / mixed | 0.79% | 0.0% | 47.1% |
| compartment / None / mediastinum / mixed | 0.79% | 0.0% | 45.3% |
| compartment / None / lungs / mixed | 0.79% | 0.0% | 45.0% |
| compartment / None / lungs / negative | 0.79% | 44.8% | 9.9% |
| compartment / None / heart / mixed | 0.79% | 0.0% | 44.5% |
| compartment / None / lungs / positive | 0.79% | 41.1% | 10.8% |
| compartment / None / airways / positive | 0.79% | 40.1% | 0.0% |
| compartment / None / airways / negative | 0.79% | 39.0% | 0.0% |
| compartment / None / chest_wall / negative | 0.79% | 5.2% | 34.2% |
| compartment / None / chest_wall / positive | 0.79% | 5.7% | 33.6% |
| compartment / None / sub_diaphragm / positive | 0.79% | 32.1% | 20.6% |
| compartment / None / heart / positive | 0.79% | 0.1% | 30.6% |
| compartment / None / heart / negative | 0.79% | 0.1% | 30.4% |

## meaning_all: most mixed missions (weight x mixing)

| mission | sampler weight | image mixing | appearance mixing |
|---|---|---|---|
| any / None / None / None | 15.00% | 45.1% | 0.0% |
| compartment / None / sub_diaphragm / negative | 1.07% | 48.9% | 0.0% |
| compartment / None / lungs / positive | 1.07% | 48.7% | 0.0% |
| compartment / None / mediastinum / positive | 1.07% | 48.4% | 0.0% |
| compartment / None / sub_diaphragm / positive | 1.07% | 47.4% | 0.0% |
| compartment / None / mediastinum / negative | 1.07% | 46.7% | 0.0% |
| compartment / None / lungs / negative | 1.07% | 45.4% | 0.0% |
| compartment / None / chest_wall / negative | 1.07% | 40.3% | 0.0% |
| compartment / None / chest_wall / positive | 1.07% | 40.2% | 0.0% |
| compartment / None / airways / positive | 1.07% | 40.1% | 0.0% |
| compartment / None / airways / negative | 1.07% | 39.0% | 0.0% |
| compartment / None / heart / negative | 1.07% | 32.2% | 0.0% |
| compartment / None / heart / positive | 1.07% | 30.1% | 0.0% |
| family / t1_density@mediastinum / None / None | 0.45% | 49.6% | 0.0% |
| family / t1_density@sub_diaphragm / None / None | 0.45% | 48.0% | 0.0% |

## pure: most mixed missions (weight x mixing)

| mission | sampler weight | image mixing | appearance mixing |
|---|---|---|---|
| fine / t1_grow@lungs / None / negative / dense | 0.27% | 4.7% | 0.0% |
| family / t1_displace@chest_wall / None / None / dense | 0.30% | 3.5% | 0.0% |
| fine / t1_cutpaste@lungs / None / positive / lucent | 0.27% | 3.6% | 0.0% |
| fine / t1_displace@chest_wall / None / negative / dense | 0.27% | 3.6% | 0.0% |
| family / t1_displace@lungs / None / None / lucent | 0.30% | 3.2% | 0.0% |
| fine / t1_displace@lungs / None / positive / lucent | 0.27% | 3.5% | 0.0% |
| fine / t1_displace@chest_wall / None / positive / dense | 0.27% | 3.4% | 0.0% |
| family / t1_grow@lungs / None / None / dense | 0.30% | 3.0% | 0.0% |
| family / t1_cutpaste@lungs / None / None / lucent | 0.30% | 2.9% | 0.0% |
| fine / t1_displace@mediastinum / None / negative / lucent | 0.27% | 3.0% | 0.0% |
| family / t1_displace@mediastinum / None / None / lucent | 0.30% | 2.7% | 0.0% |
| fine / t1_displace@lungs / None / negative / lucent | 0.27% | 2.9% | 0.0% |
| any / None / None / None / lucent | 7.50% | 0.1% | 0.0% |
| family / t1_displace@chest_wall / None / None / lucent | 0.30% | 2.5% | 0.0% |
| fine / t1_displace@lungs / None / negative / dense | 0.27% | 2.8% | 0.0% |
