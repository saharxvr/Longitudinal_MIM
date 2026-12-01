# Few-shot review: run_few_shot_6_9_12

Exploratory (FEW_SHOT_DIFF_PLAN.md section 6): ICU-100 is a reused cohort; nothing is selected here.

Heads (best_<arm>.pt by synthetic selection score):

- dcama: epoch 12, selection score 0.484
- fsdiff: epoch 22, selection score 0.485
- memory: epoch 16, selection score 0.493
- none: epoch 14, selection score 0.200

## ICU-100: mean clinician F1

Supports: clinician consensus masks of other pairs (leave-group-out, 10 groups), 10 draws per n, pool 88 non-empty pairs. Scoring: |score| > 0.75, components > 250 px (512 scale), F1 averaged over the five clinicians. Arm A reference (earlier evaluation): one-to-many 0.510, one-to-one 0.475.

| predictor | n | one-to-many (draw mean +- SD) | 95% CI | draw ensemble | one-to-one legacy | one-to-many vs consensus |
|---|---|---|---|---|---|---|
| arm_a_supervised | 0 | 0.506 +- 0.000 | 0.445-0.563 | - | 0.470 | 0.519 |
| memory | 1 | 0.253 +- 0.045 | 0.213-0.295 | 0.168 | 0.240 | 0.236 |
| memory | 4 | 0.270 +- 0.015 | 0.226-0.316 | 0.220 | 0.255 | 0.261 |
| memory | 16 | 0.299 +- 0.008 | 0.249-0.352 | 0.277 | 0.284 | 0.294 |
| memory | 64 | 0.305 +- 0.008 | 0.254-0.359 | 0.298 | 0.289 | 0.311 |
| fsdiff | 1 | 0.280 +- 0.036 | 0.237-0.324 | 0.170 | 0.265 | 0.276 |
| fsdiff | 4 | 0.301 +- 0.021 | 0.247-0.356 | 0.267 | 0.284 | 0.308 |
| fsdiff | 16 | 0.336 +- 0.012 | 0.280-0.392 | 0.325 | 0.319 | 0.339 |
| fsdiff | 64 | 0.347 +- 0.007 | 0.288-0.405 | 0.337 | 0.334 | 0.349 |
| dcama | 1 | 0.271 +- 0.043 | 0.224-0.317 | 0.151 | 0.258 | 0.275 |
| dcama | 4 | 0.310 +- 0.018 | 0.255-0.367 | 0.251 | 0.294 | 0.326 |
| dcama | 16 | 0.326 +- 0.008 | 0.268-0.387 | 0.317 | 0.308 | 0.342 |
| dcama | 64 | 0.324 +- 0.004 | 0.265-0.386 | 0.322 | 0.305 | 0.333 |
| none | 0 | 0.153 +- 0.000 | 0.101-0.209 | - | 0.140 | 0.142 |
| fsdiff_n0 | 0 | 0.291 +- 0.000 | 0.239-0.342 | - | 0.274 | 0.292 |
| training_free_knn | 1 | 0.050 +- 0.034 | 0.036-0.065 | 0.000 | 0.047 | 0.053 |
| training_free_knn | 4 | 0.045 +- 0.022 | 0.028-0.065 | 0.000 | 0.043 | 0.052 |
| training_free_knn | 16 | 0.025 +- 0.011 | 0.008-0.045 | 0.000 | 0.024 | 0.033 |
| training_free_knn | 64 | 0.015 +- 0.005 | 0.000-0.037 | 0.000 | 0.015 | 0.022 |
| training_free_prototype | 1 | 0.123 +- 0.010 | 0.115-0.131 | 0.000 | 0.101 | 0.093 |
| training_free_prototype | 4 | 0.146 +- 0.006 | 0.136-0.157 | 0.211 | 0.125 | 0.114 |
| training_free_prototype | 16 | 0.156 +- 0.003 | 0.146-0.168 | 0.169 | 0.136 | 0.127 |
| training_free_prototype | 64 | 0.157 +- 0.001 | 0.147-0.169 | 0.159 | 0.138 | 0.128 |

Paired pair-bootstrap difference vs arm A (one-to-many, draw mean):

| predictor - arm A | n | difference | 95% CI |
|---|---|---|---|
| dcama | 1 | -0.235 | -0.295 to -0.175 |
| dcama | 4 | -0.196 | -0.261 to -0.131 |
| dcama | 16 | -0.180 | -0.247 to -0.110 |
| dcama | 64 | -0.182 | -0.249 to -0.110 |
| fsdiff | 1 | -0.226 | -0.279 to -0.171 |
| fsdiff | 4 | -0.205 | -0.263 to -0.148 |
| fsdiff | 16 | -0.170 | -0.229 to -0.112 |
| fsdiff | 64 | -0.159 | -0.217 to -0.099 |
| memory | 1 | -0.253 | -0.306 to -0.199 |
| memory | 4 | -0.236 | -0.289 to -0.181 |
| memory | 16 | -0.207 | -0.264 to -0.149 |
| memory | 64 | -0.201 | -0.259 to -0.141 |
| training_free_prototype | 1 | -0.383 | -0.438 to -0.324 |
| training_free_prototype | 4 | -0.360 | -0.414 to -0.303 |
| training_free_prototype | 16 | -0.350 | -0.403 to -0.292 |
| training_free_prototype | 64 | -0.349 | -0.402 to -0.291 |
| training_free_knn | 1 | -0.456 | -0.511 to -0.398 |
| training_free_knn | 4 | -0.461 | -0.515 to -0.403 |
| training_free_knn | 16 | -0.481 | -0.538 to -0.419 |
| training_free_knn | 64 | -0.491 | -0.549 to -0.428 |

![ICU F1 vs support size](icu_curves.png)

## Synthetic validation (selection manifest, n = 16, first draw, 4 queries per task)

Mean signed Dice of the shown queries (|p| > 0.5 vs GT > 0.001); arm A was trained on these families.

| task | arm_a_supervised | memory | fsdiff | dcama | none |
|---|---|---|---|---|---|
| [consolidation|appearance](val/consolidation_appearance.png) | 0.38 | 0.50 | 0.47 | 0.56 | 0.34 |
| [consolidation|disappearance](val/consolidation_disappearance.png) | 0.49 | 0.51 | 0.61 | 0.43 | 0.27 |
| [fluid_overload|appearance](val/fluid_overload_appearance.png) | 0.43 | 0.44 | 0.37 | 0.37 | 0.00 |
| [fluid_overload|disappearance](val/fluid_overload_disappearance.png) | 0.90 | 0.75 | 0.77 | 0.79 | 0.23 |
| [pleural_effusion|appearance](val/pleural_effusion_appearance.png) | 0.37 | 0.41 | 0.39 | 0.35 | 0.02 |
| [pleural_effusion|disappearance](val/pleural_effusion_disappearance.png) | 0.88 | 0.36 | 0.52 | 0.47 | 0.03 |
| [pneumothorax|appearance](val/pneumothorax_appearance.png) | 0.62 | 0.08 | 0.08 | 0.11 | 0.00 |
| [pneumothorax|disappearance](val/pneumothorax_disappearance.png) | 0.82 | 0.12 | 0.15 | 0.27 | 0.02 |

## ICU pairs (maps at n = 16; per-pair one-to-many F1, mean of readers)

| pair | consensus components | arm_a_supervised | memory | fsdiff | dcama | none |
|---|---|---|---|---|---|---|
| [pair1](icu/pair1.png) | 1 | 0.00 | 0.10 | 0.00 | 0.13 | 0.00 |
| [pair2](icu/pair2.png) | 2 | 0.65 | 0.65 | 0.08 | 0.00 | 0.23 |
| [pair3](icu/pair3.png) | 1 | 0.77 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair4](icu/pair4.png) | 3 | 0.28 | 0.48 | 0.48 | 0.33 | 0.21 |
| [pair5](icu/pair5.png) | 3 | 0.58 | 0.00 | 0.00 | 0.18 | 0.00 |
| [pair6](icu/pair6.png) | 1 | 0.13 | 0.00 | 0.00 | 0.67 | 0.00 |
| [pair7](icu/pair7.png) | 1 | 0.44 | 0.67 | 0.27 | 0.00 | 0.00 |
| [pair8](icu/pair8.png) | 2 | 0.87 | 0.61 | 0.61 | 0.79 | 0.52 |
| [pair9](icu/pair9.png) | 2 | 0.92 | 0.60 | 0.84 | 0.00 | 0.00 |
| [pair10](icu/pair10.png) | 1 | 0.00 | 0.53 | 0.62 | 0.53 | 0.00 |
| [pair11](icu/pair11.png) | 2 | 0.80 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair12](icu/pair12.png) | 0 | 0.40 | 0.20 | 0.20 | 0.13 | 0.13 |
| [pair13](icu/pair13.png) | 2 | 0.93 | 0.56 | 0.90 | 0.56 | 0.00 |
| [pair14](icu/pair14.png) | 0 | 0.13 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair15](icu/pair15.png) | 2 | 1.00 | 0.97 | 0.75 | 0.87 | 0.49 |
| [pair16](icu/pair16.png) | 1 | 0.58 | 0.21 | 0.20 | 0.20 | 0.00 |
| [pair17](icu/pair17.png) | 2 | 0.47 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair18](icu/pair18.png) | 2 | 0.15 | 0.15 | 0.00 | 0.23 | 0.00 |
| [pair19](icu/pair19.png) | 1 | 0.21 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair20](icu/pair20.png) | 2 | 0.75 | 0.00 | 0.70 | 0.50 | 0.00 |
| [pair21](icu/pair21.png) | 4 | 0.61 | 0.08 | 0.08 | 0.00 | 0.00 |
| [pair22](icu/pair22.png) | 3 | 0.56 | 0.07 | 0.23 | 0.00 | 0.10 |
| [pair23](icu/pair23.png) | 2 | 0.45 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair24](icu/pair24.png) | 3 | 0.00 | 0.46 | 0.00 | 0.55 | 0.00 |
| [pair25](icu/pair25.png) | 1 | 0.45 | 0.15 | 0.62 | 0.57 | 0.00 |
| [pair26](icu/pair26.png) | 1 | 0.63 | 0.48 | 0.00 | 0.63 | 0.00 |
| [pair27](icu/pair27.png) | 1 | 0.80 | 0.57 | 0.80 | 0.80 | 0.00 |
| [pair28](icu/pair28.png) | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| [pair29](icu/pair29.png) | 2 | 0.29 | 0.47 | 0.47 | 0.85 | 0.36 |
| [pair30](icu/pair30.png) | 1 | 0.00 | 0.00 | 0.20 | 0.25 | 0.00 |
| [pair31](icu/pair31.png) | 1 | 0.43 | 0.10 | 0.59 | 0.00 | 0.00 |
| [pair32](icu/pair32.png) | 2 | 0.49 | 0.10 | 0.10 | 0.10 | 0.00 |
| [pair33](icu/pair33.png) | 3 | 0.52 | 0.37 | 0.00 | 0.58 | 0.00 |
| [pair34](icu/pair34.png) | 1 | 0.00 | 0.00 | 0.00 | 0.10 | 0.00 |
| [pair35](icu/pair35.png) | 0 | 0.20 | 0.13 | 0.20 | 0.00 | 0.20 |
| [pair36](icu/pair36.png) | 2 | 0.54 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair37](icu/pair37.png) | 0 | 0.08 | 0.00 | 0.00 | 0.00 | 0.20 |
| [pair38](icu/pair38.png) | 0 | 0.21 | 0.30 | 0.30 | 0.30 | 0.43 |
| [pair39](icu/pair39.png) | 2 | 0.72 | 0.68 | 0.68 | 0.68 | 0.68 |
| [pair40](icu/pair40.png) | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair41](icu/pair41.png) | 1 | 0.00 | 0.18 | 0.00 | 0.10 | 0.00 |
| [pair42](icu/pair42.png) | 2 | 0.00 | 0.37 | 0.73 | 0.53 | 0.00 |
| [pair43](icu/pair43.png) | 1 | 0.50 | 0.20 | 0.20 | 0.45 | 0.08 |
| [pair44](icu/pair44.png) | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair45](icu/pair45.png) | 1 | 1.00 | 0.00 | 0.57 | 0.00 | 0.00 |
| [pair46](icu/pair46.png) | 1 | 0.20 | 0.00 | 0.20 | 0.00 | 0.20 |
| [pair47](icu/pair47.png) | 2 | 0.67 | 0.13 | 0.39 | 0.13 | 0.13 |
| [pair48](icu/pair48.png) | 0 | 0.23 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair49](icu/pair49.png) | 2 | 0.33 | 0.29 | 0.36 | 0.00 | 0.00 |
| [pair50](icu/pair50.png) | 0 | 0.40 | 0.20 | 0.00 | 0.20 | 0.00 |
| [pair51](icu/pair51.png) | 1 | 0.93 | 0.93 | 0.63 | 0.00 | 0.80 |
| [pair52](icu/pair52.png) | 1 | 0.51 | 0.80 | 0.27 | 0.80 | 0.13 |
| [pair53](icu/pair53.png) | 2 | 0.67 | 0.53 | 0.53 | 0.53 | 0.55 |
| [pair54](icu/pair54.png) | 0 | 0.40 | 0.00 | 0.20 | 0.20 | 0.00 |
| [pair55](icu/pair55.png) | 1 | 0.47 | 0.40 | 0.40 | 0.50 | 0.40 |
| [pair56](icu/pair56.png) | 1 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| [pair57](icu/pair57.png) | 0 | 0.13 | 0.00 | 0.10 | 0.00 | 0.00 |
| [pair58](icu/pair58.png) | 4 | 0.43 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair59](icu/pair59.png) | 1 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair60](icu/pair60.png) | 1 | 0.10 | 0.20 | 0.00 | 0.20 | 0.00 |
| [pair61](icu/pair61.png) | 1 | 0.00 | 0.08 | 0.13 | 0.10 | 0.17 |
| [pair62](icu/pair62.png) | 1 | 0.93 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair63](icu/pair63.png) | 1 | 0.70 | 0.33 | 0.37 | 0.35 | 0.35 |
| [pair64](icu/pair64.png) | 2 | 0.93 | 0.40 | 0.00 | 0.78 | 0.00 |
| [pair65](icu/pair65.png) | 2 | 0.20 | 0.13 | 0.13 | 0.13 | 0.20 |
| [pair66](icu/pair66.png) | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair67](icu/pair67.png) | 1 | 0.40 | 0.23 | 0.33 | 0.47 | 0.33 |
| [pair68](icu/pair68.png) | 0 | 0.20 | 0.13 | 0.00 | 0.20 | 0.00 |
| [pair69](icu/pair69.png) | 1 | 0.65 | 0.65 | 0.93 | 0.93 | 0.46 |
| [pair70](icu/pair70.png) | 2 | 0.00 | 0.23 | 0.00 | 0.00 | 0.00 |
| [pair71](icu/pair71.png) | 4 | 0.00 | 0.31 | 0.08 | 0.10 | 0.31 |
| [pair72](icu/pair72.png) | 2 | 0.43 | 0.00 | 0.33 | 0.00 | 0.00 |
| [pair73](icu/pair73.png) | 0 | 0.53 | 0.00 | 0.00 | 0.00 | 0.20 |
| [pair74](icu/pair74.png) | 2 | 0.70 | 0.27 | 0.27 | 0.13 | 0.00 |
| [pair75](icu/pair75.png) | 2 | 0.63 | 0.18 | 0.23 | 0.10 | 0.53 |
| [pair76](icu/pair76.png) | 2 | 0.31 | 0.00 | 0.37 | 0.35 | 0.00 |
| [pair77](icu/pair77.png) | 1 | 0.00 | 0.00 | 0.50 | 0.00 | 0.00 |
| [pair78](icu/pair78.png) | 0 | 0.20 | 0.00 | 0.00 | 0.27 | 0.00 |
| [pair79](icu/pair79.png) | 2 | 0.33 | 0.20 | 0.27 | 0.27 | 0.13 |
| [pair80](icu/pair80.png) | 1 | 0.53 | 0.20 | 0.53 | 0.80 | 0.20 |
| [pair81](icu/pair81.png) | 2 | 0.72 | 0.30 | 0.40 | 0.00 | 0.00 |
| [pair82](icu/pair82.png) | 1 | 0.30 | 0.12 | 0.08 | 0.30 | 0.08 |
| [pair83](icu/pair83.png) | 1 | 1.00 | 0.62 | 0.82 | 0.87 | 0.27 |
| [pair84](icu/pair84.png) | 1 | 0.63 | 0.35 | 0.63 | 0.45 | 0.13 |
| [pair85](icu/pair85.png) | 1 | 0.77 | 0.00 | 0.00 | 0.00 | 0.10 |
| [pair86](icu/pair86.png) | 1 | 0.60 | 0.00 | 0.08 | 0.10 | 0.00 |
| [pair87](icu/pair87.png) | 1 | 0.00 | 0.48 | 0.00 | 0.20 | 0.00 |
| [pair88](icu/pair88.png) | 1 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 |
| [pair89](icu/pair89.png) | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair90](icu/pair90.png) | 1 | 0.47 | 0.10 | 0.20 | 0.13 | 0.00 |
| [pair91](icu/pair91.png) | 3 | 0.96 | 0.75 | 0.60 | 0.00 | 0.00 |
| [pair92](icu/pair92.png) | 1 | 0.54 | 0.34 | 0.47 | 0.60 | 0.00 |
| [pair93](icu/pair93.png) | 1 | 0.74 | 0.93 | 0.57 | 0.80 | 0.00 |
| [pair94](icu/pair94.png) | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair95](icu/pair95.png) | 2 | 0.93 | 0.08 | 0.08 | 0.00 | 0.00 |
| [pair96](icu/pair96.png) | 2 | 1.00 | 0.96 | 0.80 | 1.00 | 0.58 |
| [pair97](icu/pair97.png) | 2 | 0.53 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair98](icu/pair98.png) | 2 | 0.63 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair99](icu/pair99.png) | 1 | 0.12 | 0.08 | 0.13 | 0.13 | 0.10 |
| [pair100](icu/pair100.png) | 2 | 0.87 | 0.28 | 0.23 | 0.28 | 0.37 |
