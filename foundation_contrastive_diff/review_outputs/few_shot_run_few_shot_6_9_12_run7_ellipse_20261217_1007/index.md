# Few-shot review: run_few_shot_6_9_12_run7_ellipse

ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result); the F1 to expect from a support format or n chosen on it is the cross-validated table of the support study. Consensus supports (>= 3 of 5) are the reference format.

Heads (best_<arm>.pt by synthetic selection score):

- dcama: epoch 20, selection score 0.588
- fsdiff: epoch 15, selection score 0.584
- memory: epoch 20, selection score 0.577
- none: epoch 15, selection score 0.242

## ICU-100: mean clinician F1

Supports: clinician consensus masks of other patients' pairs (leave-group-out, 10 groups of patients), 10 draws per n, pool 100 non-empty pairs. Scoring: |score| > 0.75, components > 250 px (512 scale), F1 averaged over the five clinicians. Arm A reference (earlier evaluation): one-to-many 0.510, one-to-one 0.475.

| predictor | n | one-to-many (draw mean +- SD) | 95% CI | draw ensemble | one-to-one legacy | one-to-many vs consensus |
|---|---|---|---|---|---|---|
| arm_a_supervised | 0 | 0.506 +- 0.000 | 0.445-0.563 | - | 0.470 | 0.511 |
| dcama | 1 | 0.297 +- 0.029 | 0.258-0.340 | 0.102 | 0.272 | 0.330 |
| dcama | 4 | 0.349 +- 0.018 | 0.298-0.404 | 0.269 | 0.325 | 0.351 |
| dcama | 16 | 0.378 +- 0.010 | 0.318-0.437 | 0.376 | 0.352 | 0.371 |
| dcama | 64 | 0.381 +- 0.006 | 0.317-0.444 | 0.380 | 0.352 | 0.362 |
| fsdiff | 1 | 0.326 +- 0.024 | 0.275-0.380 | 0.236 | 0.304 | 0.332 |
| fsdiff | 4 | 0.381 +- 0.022 | 0.326-0.436 | 0.332 | 0.356 | 0.366 |
| fsdiff | 16 | 0.421 +- 0.010 | 0.360-0.481 | 0.426 | 0.390 | 0.403 |
| fsdiff | 64 | 0.439 +- 0.006 | 0.375-0.502 | 0.446 | 0.411 | 0.418 |
| memory | 1 | 0.286 +- 0.020 | 0.237-0.340 | 0.187 | 0.267 | 0.290 |
| memory | 4 | 0.336 +- 0.019 | 0.279-0.393 | 0.284 | 0.310 | 0.333 |
| memory | 16 | 0.371 +- 0.016 | 0.308-0.432 | 0.357 | 0.340 | 0.369 |
| memory | 64 | 0.383 +- 0.007 | 0.317-0.446 | 0.384 | 0.355 | 0.388 |
| none | 0 | 0.158 +- 0.000 | 0.101-0.220 | - | 0.152 | 0.149 |
| fsdiff_n0 | 0 | 0.294 +- 0.000 | 0.229-0.356 | - | 0.281 | 0.292 |
| training_free_knn | 1 | 0.145 +- 0.034 | 0.124-0.165 | 0.000 | 0.128 | 0.186 |
| training_free_knn | 4 | 0.140 +- 0.039 | 0.112-0.167 | 0.000 | 0.128 | 0.141 |
| training_free_knn | 16 | 0.082 +- 0.038 | 0.049-0.116 | 0.024 | 0.076 | 0.063 |
| training_free_knn | 64 | 0.056 +- 0.018 | 0.008-0.112 | 0.033 | 0.053 | 0.040 |
| training_free_prototype | 1 | 0.133 +- 0.010 | 0.123-0.144 | 0.069 | 0.112 | 0.260 |
| training_free_prototype | 4 | 0.149 +- 0.008 | 0.139-0.160 | 0.216 | 0.127 | 0.284 |
| training_free_prototype | 16 | 0.158 +- 0.003 | 0.148-0.170 | 0.173 | 0.138 | 0.293 |
| training_free_prototype | 64 | 0.162 +- 0.001 | 0.151-0.174 | 0.162 | 0.142 | 0.297 |

Paired pair-bootstrap difference vs arm A (one-to-many, draw mean):

| predictor - arm A | n | difference | 95% CI |
|---|---|---|---|
| dcama | 1 | -0.209 | -0.263 to -0.152 |
| dcama | 4 | -0.157 | -0.211 to -0.101 |
| dcama | 16 | -0.128 | -0.189 to -0.066 |
| dcama | 64 | -0.125 | -0.192 to -0.060 |
| fsdiff | 1 | -0.180 | -0.233 to -0.125 |
| fsdiff | 4 | -0.125 | -0.184 to -0.068 |
| fsdiff | 16 | -0.085 | -0.146 to -0.025 |
| fsdiff | 64 | -0.067 | -0.132 to -0.001 |
| memory | 1 | -0.220 | -0.278 to -0.158 |
| memory | 4 | -0.170 | -0.232 to -0.106 |
| memory | 16 | -0.135 | -0.200 to -0.071 |
| memory | 64 | -0.123 | -0.191 to -0.056 |
| training_free_prototype | 1 | -0.373 | -0.425 to -0.316 |
| training_free_prototype | 4 | -0.357 | -0.410 to -0.300 |
| training_free_prototype | 16 | -0.348 | -0.401 to -0.291 |
| training_free_prototype | 64 | -0.344 | -0.398 to -0.287 |
| training_free_knn | 1 | -0.361 | -0.418 to -0.301 |
| training_free_knn | 4 | -0.366 | -0.423 to -0.309 |
| training_free_knn | 16 | -0.424 | -0.485 to -0.365 |
| training_free_knn | 64 | -0.450 | -0.524 to -0.373 |

![ICU F1 vs support size](icu_curves.png)

## Secondary: threshold chosen on synthetic validation (ICU at n = 16)

Per predictor, the threshold with the best one-to-many component F1 on the synthetic validation tasks (n = 16, ellipse supports and ellipse references, components > 250 px, task mean; ties go to 0.75). No ICU information is used; arm A is calibrated on its own validation families. Primary metric: the table above.

| predictor | chosen threshold | val F1 at chosen | val F1 at primary | ICU one-to-many at chosen (95% CI) | ICU at primary | vs arm A at chosen (95% CI) |
|---|---|---|---|---|---|---|
| dcama | 0.3 | 0.561 | 0.512 | 0.470 (0.421-0.521) | 0.378 | -0.012 (-0.067 to +0.050) |
| fsdiff | 0.3 | 0.551 | 0.512 | 0.486 (0.437-0.534) | 0.421 | +0.004 (-0.043 to +0.054) |
| fsdiff_n0 | 0.3 | 0.394 | 0.282 | 0.351 (0.298-0.406) | 0.294 | - |
| memory | 0.3 | 0.556 | 0.497 | 0.453 (0.398-0.511) | 0.371 | -0.028 (-0.090 to +0.038) |
| none | 0.3 | 0.378 | 0.255 | 0.251 (0.191-0.317) | 0.158 | - |
| arm_a_supervised | 0.3 | 0.652 | 0.600 | 0.482 (0.430-0.536) | 0.506 | - |

## Synthetic validation (selection manifest, n = 16, first draw, 4 queries per task)

Mean signed Dice of the shown queries (|p| > 0.5 vs GT > 0.001); arm A was trained on these families.

| task | arm_a_supervised | dcama | fsdiff | memory | none |
|---|---|---|---|---|---|
| [consolidation|appearance](val/consolidation_appearance.png) | 0.37 | 0.32 | 0.52 | 0.36 | 0.28 |
| [consolidation|disappearance](val/consolidation_disappearance.png) | 0.49 | 0.53 | 0.63 | 0.64 | 0.34 |
| [fluid_overload|appearance](val/fluid_overload_appearance.png) | 0.43 | 0.39 | 0.36 | 0.33 | 0.02 |
| [fluid_overload|disappearance](val/fluid_overload_disappearance.png) | 0.90 | 0.81 | 0.79 | 0.80 | 0.24 |
| [pleural_effusion|appearance](val/pleural_effusion_appearance.png) | 0.37 | 0.43 | 0.42 | 0.49 | 0.00 |
| [pleural_effusion|disappearance](val/pleural_effusion_disappearance.png) | 0.88 | 0.64 | 0.58 | 0.55 | 0.01 |
| [pneumothorax|appearance](val/pneumothorax_appearance.png) | 0.62 | 0.42 | 0.36 | 0.40 | 0.07 |
| [pneumothorax|disappearance](val/pneumothorax_disappearance.png) | 0.82 | 0.60 | 0.61 | 0.59 | 0.04 |

## ICU pairs (maps at n = 16; per-pair one-to-many F1, mean of readers)

| pair | consensus components | arm_a_supervised | dcama | fsdiff | memory | none |
|---|---|---|---|---|---|---|
| [pair1](icu/pair1.png) | 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair2](icu/pair2.png) | 4 | 0.65 | 0.08 | 0.08 | 0.08 | 0.00 |
| [pair3](icu/pair3.png) | 5 | 0.77 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair4](icu/pair4.png) | 7 | 0.28 | 0.48 | 0.60 | 0.60 | 0.00 |
| [pair5](icu/pair5.png) | 4 | 0.58 | 0.58 | 0.00 | 0.58 | 0.00 |
| [pair6](icu/pair6.png) | 3 | 0.13 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair7](icu/pair7.png) | 5 | 0.44 | 0.67 | 0.67 | 0.67 | 0.27 |
| [pair8](icu/pair8.png) | 4 | 0.87 | 0.93 | 0.94 | 0.93 | 0.10 |
| [pair9](icu/pair9.png) | 3 | 0.92 | 0.66 | 0.84 | 0.60 | 0.38 |
| [pair10](icu/pair10.png) | 4 | 0.00 | 0.62 | 0.62 | 0.62 | 0.00 |
| [pair11](icu/pair11.png) | 2 | 0.80 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair12](icu/pair12.png) | 5 | 0.40 | 0.20 | 0.40 | 0.13 | 0.40 |
| [pair13](icu/pair13.png) | 5 | 0.93 | 0.64 | 0.64 | 0.64 | 0.00 |
| [pair14](icu/pair14.png) | 3 | 0.13 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair15](icu/pair15.png) | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| [pair16](icu/pair16.png) | 4 | 0.58 | 0.53 | 0.38 | 0.53 | 0.20 |
| [pair17](icu/pair17.png) | 4 | 0.47 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair18](icu/pair18.png) | 5 | 0.15 | 0.23 | 0.08 | 0.00 | 0.00 |
| [pair19](icu/pair19.png) | 3 | 0.21 | 0.64 | 0.68 | 0.68 | 0.00 |
| [pair20](icu/pair20.png) | 2 | 0.75 | 0.00 | 0.70 | 0.00 | 0.00 |
| [pair21](icu/pair21.png) | 4 | 0.61 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair22](icu/pair22.png) | 4 | 0.56 | 0.51 | 0.41 | 0.18 | 0.00 |
| [pair23](icu/pair23.png) | 3 | 0.45 | 0.00 | 0.57 | 0.49 | 0.00 |
| [pair24](icu/pair24.png) | 1 | 0.00 | 1.00 | 0.60 | 1.00 | 0.00 |
| [pair25](icu/pair25.png) | 5 | 0.45 | 0.10 | 0.57 | 0.15 | 0.00 |
| [pair26](icu/pair26.png) | 2 | 0.63 | 0.93 | 0.93 | 0.93 | 0.00 |
| [pair27](icu/pair27.png) | 3 | 0.80 | 0.80 | 0.80 | 0.40 | 0.00 |
| [pair28](icu/pair28.png) | 2 | 1.00 | 0.90 | 1.00 | 1.00 | 1.00 |
| [pair29](icu/pair29.png) | 3 | 0.29 | 0.47 | 0.47 | 0.47 | 0.47 |
| [pair30](icu/pair30.png) | 2 | 0.00 | 0.27 | 0.27 | 0.27 | 0.00 |
| [pair31](icu/pair31.png) | 3 | 0.43 | 0.82 | 0.73 | 0.55 | 0.00 |
| [pair32](icu/pair32.png) | 3 | 0.49 | 0.12 | 0.10 | 0.10 | 0.00 |
| [pair33](icu/pair33.png) | 2 | 0.52 | 0.00 | 0.67 | 0.00 | 0.00 |
| [pair34](icu/pair34.png) | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair35](icu/pair35.png) | 4 | 0.20 | 0.00 | 0.20 | 0.20 | 0.20 |
| [pair36](icu/pair36.png) | 3 | 0.54 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair37](icu/pair37.png) | 6 | 0.08 | 0.20 | 0.00 | 0.33 | 0.00 |
| [pair38](icu/pair38.png) | 4 | 0.21 | 0.47 | 0.30 | 0.47 | 0.10 |
| [pair39](icu/pair39.png) | 4 | 0.72 | 0.68 | 0.58 | 0.68 | 0.48 |
| [pair40](icu/pair40.png) | 2 | 0.00 | 0.53 | 0.53 | 0.53 | 0.00 |
| [pair41](icu/pair41.png) | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair42](icu/pair42.png) | 1 | 0.00 | 0.37 | 0.00 | 0.20 | 0.20 |
| [pair43](icu/pair43.png) | 3 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| [pair44](icu/pair44.png) | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.93 |
| [pair45](icu/pair45.png) | 2 | 1.00 | 0.00 | 0.80 | 0.00 | 0.00 |
| [pair46](icu/pair46.png) | 4 | 0.20 | 0.20 | 0.53 | 0.20 | 0.20 |
| [pair47](icu/pair47.png) | 3 | 0.67 | 0.13 | 0.13 | 0.13 | 0.00 |
| [pair48](icu/pair48.png) | 3 | 0.23 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair49](icu/pair49.png) | 3 | 0.33 | 0.47 | 0.10 | 0.36 | 0.33 |
| [pair50](icu/pair50.png) | 5 | 0.40 | 0.30 | 0.00 | 0.40 | 0.00 |
| [pair51](icu/pair51.png) | 2 | 0.93 | 0.60 | 0.93 | 0.93 | 0.00 |
| [pair52](icu/pair52.png) | 2 | 0.51 | 0.80 | 0.80 | 0.27 | 0.27 |
| [pair53](icu/pair53.png) | 2 | 0.67 | 0.75 | 0.75 | 0.75 | 0.53 |
| [pair54](icu/pair54.png) | 2 | 0.40 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair55](icu/pair55.png) | 3 | 0.47 | 0.40 | 0.40 | 0.40 | 0.40 |
| [pair56](icu/pair56.png) | 1 | 0.00 | 1.00 | 0.87 | 0.00 | 0.00 |
| [pair57](icu/pair57.png) | 4 | 0.13 | 0.00 | 0.40 | 0.40 | 0.00 |
| [pair58](icu/pair58.png) | 2 | 0.43 | 0.00 | 0.00 | 0.57 | 0.00 |
| [pair59](icu/pair59.png) | 4 | 0.40 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair60](icu/pair60.png) | 3 | 0.10 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair61](icu/pair61.png) | 6 | 0.00 | 0.13 | 0.15 | 0.13 | 0.13 |
| [pair62](icu/pair62.png) | 2 | 0.93 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair63](icu/pair63.png) | 4 | 0.70 | 0.56 | 0.70 | 0.47 | 0.29 |
| [pair64](icu/pair64.png) | 2 | 0.93 | 0.53 | 0.53 | 0.53 | 0.00 |
| [pair65](icu/pair65.png) | 4 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair66](icu/pair66.png) | 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair67](icu/pair67.png) | 3 | 0.40 | 0.33 | 0.30 | 0.35 | 0.00 |
| [pair68](icu/pair68.png) | 4 | 0.20 | 0.20 | 0.00 | 0.20 | 0.20 |
| [pair69](icu/pair69.png) | 1 | 0.65 | 0.50 | 1.00 | 1.00 | 1.00 |
| [pair70](icu/pair70.png) | 3 | 0.00 | 0.00 | 0.50 | 0.00 | 0.60 |
| [pair71](icu/pair71.png) | 4 | 0.00 | 0.00 | 0.43 | 0.00 | 0.67 |
| [pair72](icu/pair72.png) | 3 | 0.43 | 0.00 | 0.00 | 0.13 | 0.00 |
| [pair73](icu/pair73.png) | 3 | 0.53 | 0.40 | 0.40 | 0.20 | 0.20 |
| [pair74](icu/pair74.png) | 3 | 0.70 | 0.53 | 0.53 | 0.40 | 0.00 |
| [pair75](icu/pair75.png) | 3 | 0.63 | 0.23 | 0.43 | 0.23 | 0.00 |
| [pair76](icu/pair76.png) | 6 | 0.31 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair77](icu/pair77.png) | 3 | 0.00 | 0.00 | 0.40 | 0.40 | 0.00 |
| [pair78](icu/pair78.png) | 5 | 0.20 | 0.20 | 0.30 | 0.20 | 0.20 |
| [pair79](icu/pair79.png) | 3 | 0.33 | 0.13 | 0.27 | 0.13 | 0.13 |
| [pair80](icu/pair80.png) | 1 | 0.53 | 0.53 | 0.53 | 0.53 | 0.20 |
| [pair81](icu/pair81.png) | 3 | 0.72 | 0.65 | 0.67 | 0.40 | 0.00 |
| [pair82](icu/pair82.png) | 5 | 0.30 | 0.00 | 0.27 | 0.30 | 0.16 |
| [pair83](icu/pair83.png) | 1 | 1.00 | 0.93 | 0.93 | 1.00 | 0.57 |
| [pair84](icu/pair84.png) | 4 | 0.63 | 0.00 | 0.00 | 0.00 | 0.63 |
| [pair85](icu/pair85.png) | 3 | 0.77 | 0.00 | 0.80 | 0.00 | 0.00 |
| [pair86](icu/pair86.png) | 2 | 0.60 | 0.33 | 0.00 | 0.00 | 0.00 |
| [pair87](icu/pair87.png) | 3 | 0.00 | 0.67 | 0.67 | 0.67 | 0.00 |
| [pair88](icu/pair88.png) | 4 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 |
| [pair89](icu/pair89.png) | 2 | 0.00 | 0.27 | 0.00 | 0.10 | 0.00 |
| [pair90](icu/pair90.png) | 3 | 0.47 | 0.13 | 0.13 | 0.20 | 0.20 |
| [pair91](icu/pair91.png) | 3 | 0.96 | 0.90 | 0.92 | 0.90 | 0.00 |
| [pair92](icu/pair92.png) | 5 | 0.54 | 0.20 | 0.20 | 0.06 | 0.20 |
| [pair93](icu/pair93.png) | 2 | 0.74 | 0.47 | 0.93 | 0.37 | 0.00 |
| [pair94](icu/pair94.png) | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair95](icu/pair95.png) | 3 | 0.93 | 0.06 | 0.08 | 0.08 | 0.00 |
| [pair96](icu/pair96.png) | 2 | 1.00 | 0.92 | 1.00 | 1.00 | 0.50 |
| [pair97](icu/pair97.png) | 3 | 0.53 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair98](icu/pair98.png) | 5 | 0.63 | 0.00 | 0.12 | 0.00 | 0.00 |
| [pair99](icu/pair99.png) | 3 | 0.12 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair100](icu/pair100.png) | 2 | 0.87 | 0.48 | 0.36 | 0.29 | 0.10 |
