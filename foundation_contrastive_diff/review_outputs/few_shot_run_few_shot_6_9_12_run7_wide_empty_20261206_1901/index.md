# Few-shot review: run_few_shot_6_9_12_run7_wide_empty

ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result); the F1 to expect from a support format or n chosen on it is the cross-validated table of the support study. Consensus supports (>= 3 of 5) are the reference format.

Heads (best_<arm>.pt by synthetic selection score):

- dcama: epoch 14, selection score 0.615
- fsdiff: epoch 14, selection score 0.601
- memory: epoch 14, selection score 0.567
- none: epoch 14, selection score 0.205

## ICU-100: mean clinician F1

Supports: clinician consensus masks of other patients' pairs (leave-group-out, 10 groups of patients), 10 draws per n, pool 100 non-empty pairs. Scoring: |score| > 0.75, components > 250 px (512 scale), F1 averaged over the five clinicians. Arm A reference (earlier evaluation): one-to-many 0.510, one-to-one 0.475.

| predictor | n | one-to-many (draw mean +- SD) | 95% CI | draw ensemble | one-to-one legacy | one-to-many vs consensus |
|---|---|---|---|---|---|---|
| arm_a_supervised | 0 | 0.506 +- 0.000 | 0.445-0.563 | - | 0.470 | 0.511 |
| fsdiff | 1 | 0.339 +- 0.027 | 0.295-0.387 | 0.210 | 0.324 | 0.359 |
| fsdiff | 4 | 0.409 +- 0.026 | 0.356-0.462 | 0.365 | 0.390 | 0.417 |
| fsdiff | 16 | 0.453 +- 0.012 | 0.397-0.506 | 0.449 | 0.432 | 0.464 |
| fsdiff | 64 | 0.456 +- 0.007 | 0.400-0.510 | 0.458 | 0.434 | 0.486 |
| memory | 1 | 0.316 +- 0.032 | 0.274-0.362 | 0.171 | 0.305 | 0.360 |
| memory | 4 | 0.366 +- 0.040 | 0.314-0.417 | 0.298 | 0.352 | 0.382 |
| memory | 16 | 0.407 +- 0.011 | 0.350-0.462 | 0.401 | 0.392 | 0.427 |
| memory | 64 | 0.425 +- 0.004 | 0.366-0.483 | 0.416 | 0.409 | 0.452 |
| dcama | 1 | 0.313 +- 0.034 | 0.275-0.352 | 0.146 | 0.297 | 0.364 |
| dcama | 4 | 0.375 +- 0.020 | 0.323-0.429 | 0.327 | 0.356 | 0.398 |
| dcama | 16 | 0.410 +- 0.011 | 0.354-0.466 | 0.392 | 0.387 | 0.430 |
| dcama | 64 | 0.417 +- 0.004 | 0.356-0.476 | 0.416 | 0.395 | 0.428 |
| none | 0 | 0.155 +- 0.000 | 0.101-0.212 | - | 0.149 | 0.146 |
| fsdiff_n0 | 0 | 0.266 +- 0.000 | 0.204-0.326 | - | 0.256 | 0.291 |

Paired pair-bootstrap difference vs arm A (one-to-many, draw mean):

| predictor - arm A | n | difference | 95% CI |
|---|---|---|---|
| dcama | 1 | -0.193 | -0.248 to -0.136 |
| dcama | 4 | -0.131 | -0.189 to -0.070 |
| dcama | 16 | -0.096 | -0.154 to -0.034 |
| dcama | 64 | -0.089 | -0.153 to -0.020 |
| fsdiff | 1 | -0.167 | -0.222 to -0.111 |
| fsdiff | 4 | -0.097 | -0.154 to -0.039 |
| fsdiff | 16 | -0.053 | -0.112 to +0.008 |
| fsdiff | 64 | -0.050 | -0.110 to +0.012 |
| memory | 1 | -0.190 | -0.246 to -0.131 |
| memory | 4 | -0.140 | -0.198 to -0.082 |
| memory | 16 | -0.099 | -0.161 to -0.038 |
| memory | 64 | -0.081 | -0.145 to -0.018 |

![ICU F1 vs support size](icu_curves.png)

## Secondary: threshold chosen on synthetic validation (ICU at n = 16)

Per predictor, the threshold with the best one-to-many component F1 on the synthetic validation tasks (n = 16, ellipse supports and ellipse references, components > 250 px, task mean; ties go to 0.75). No ICU information is used; arm A is calibrated on its own validation families. Primary metric: the table above.

| predictor | chosen threshold | val F1 at chosen | val F1 at primary | ICU one-to-many at chosen (95% CI) | ICU at primary | vs arm A at chosen (95% CI) |
|---|---|---|---|---|---|---|
| dcama | 0.3 | 0.560 | 0.530 | 0.473 (0.430-0.520) | 0.410 | -0.008 (-0.057 to +0.047) |
| fsdiff | 0.4 | 0.539 | 0.526 | 0.488 (0.443-0.531) | 0.453 | +0.006 (-0.043 to +0.058) |
| fsdiff_n0 | 0.3 | 0.388 | 0.309 | 0.308 (0.251-0.367) | 0.266 | - |
| memory | 0.3 | 0.556 | 0.514 | 0.472 (0.425-0.519) | 0.407 | -0.010 (-0.065 to +0.047) |
| none | 0.4 | 0.377 | 0.269 | 0.226 (0.166-0.289) | 0.155 | - |
| arm_a_supervised | 0.3 | 0.652 | 0.600 | 0.482 (0.430-0.536) | 0.506 | - |

## Synthetic validation (selection manifest, n = 16, first draw, 4 queries per task)

Mean signed Dice of the shown queries (|p| > 0.5 vs GT > 0.001); arm A was trained on these families.

| task | arm_a_supervised | fsdiff | memory | dcama | none |
|---|---|---|---|---|---|
| [consolidation|appearance](val/consolidation_appearance.png) | 0.37 | 0.52 | 0.46 | 0.42 | 0.22 |
| [consolidation|disappearance](val/consolidation_disappearance.png) | 0.49 | 0.62 | 0.63 | 0.63 | 0.26 |
| [fluid_overload|appearance](val/fluid_overload_appearance.png) | 0.43 | 0.38 | 0.40 | 0.49 | 0.01 |
| [fluid_overload|disappearance](val/fluid_overload_disappearance.png) | 0.90 | 0.82 | 0.78 | 0.77 | 0.13 |
| [pleural_effusion|appearance](val/pleural_effusion_appearance.png) | 0.37 | 0.42 | 0.45 | 0.50 | 0.00 |
| [pleural_effusion|disappearance](val/pleural_effusion_disappearance.png) | 0.88 | 0.57 | 0.37 | 0.69 | 0.01 |
| [pneumothorax|appearance](val/pneumothorax_appearance.png) | 0.62 | 0.31 | 0.27 | 0.41 | 0.04 |
| [pneumothorax|disappearance](val/pneumothorax_disappearance.png) | 0.82 | 0.57 | 0.57 | 0.53 | 0.05 |

## ICU pairs (maps at n = 16; per-pair one-to-many F1, mean of readers)

| pair | consensus components | arm_a_supervised | fsdiff | memory | dcama | none |
|---|---|---|---|---|---|---|
| [pair1](icu/pair1.png) | 5 | 0.00 | 0.28 | 0.00 | 0.00 | 0.00 |
| [pair2](icu/pair2.png) | 4 | 0.65 | 0.55 | 0.08 | 0.08 | 0.00 |
| [pair3](icu/pair3.png) | 5 | 0.77 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair4](icu/pair4.png) | 7 | 0.28 | 0.60 | 0.38 | 0.60 | 0.00 |
| [pair5](icu/pair5.png) | 4 | 0.58 | 0.18 | 0.58 | 0.00 | 0.00 |
| [pair6](icu/pair6.png) | 3 | 0.13 | 0.67 | 0.37 | 0.67 | 0.00 |
| [pair7](icu/pair7.png) | 5 | 0.44 | 0.47 | 0.67 | 0.67 | 0.20 |
| [pair8](icu/pair8.png) | 4 | 0.87 | 0.93 | 0.93 | 0.93 | 0.00 |
| [pair9](icu/pair9.png) | 3 | 0.92 | 0.84 | 0.84 | 0.84 | 0.38 |
| [pair10](icu/pair10.png) | 4 | 0.00 | 0.62 | 0.62 | 0.62 | 0.00 |
| [pair11](icu/pair11.png) | 2 | 0.80 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair12](icu/pair12.png) | 5 | 0.40 | 0.00 | 0.13 | 0.20 | 0.40 |
| [pair13](icu/pair13.png) | 5 | 0.93 | 0.93 | 0.64 | 0.64 | 0.00 |
| [pair14](icu/pair14.png) | 3 | 0.13 | 0.40 | 0.20 | 0.40 | 0.20 |
| [pair15](icu/pair15.png) | 2 | 1.00 | 1.00 | 0.89 | 0.97 | 0.00 |
| [pair16](icu/pair16.png) | 4 | 0.58 | 0.53 | 0.53 | 0.53 | 0.20 |
| [pair17](icu/pair17.png) | 4 | 0.47 | 0.00 | 0.20 | 0.20 | 0.00 |
| [pair18](icu/pair18.png) | 5 | 0.15 | 0.08 | 0.08 | 0.08 | 0.00 |
| [pair19](icu/pair19.png) | 3 | 0.21 | 0.68 | 0.68 | 0.68 | 0.00 |
| [pair20](icu/pair20.png) | 2 | 0.75 | 0.70 | 0.28 | 0.70 | 0.00 |
| [pair21](icu/pair21.png) | 4 | 0.61 | 0.33 | 0.00 | 0.00 | 0.00 |
| [pair22](icu/pair22.png) | 4 | 0.56 | 0.28 | 0.63 | 0.63 | 0.00 |
| [pair23](icu/pair23.png) | 3 | 0.45 | 0.57 | 0.41 | 0.00 | 0.00 |
| [pair24](icu/pair24.png) | 1 | 0.00 | 1.00 | 0.80 | 1.00 | 0.00 |
| [pair25](icu/pair25.png) | 5 | 0.45 | 0.62 | 0.28 | 0.23 | 0.00 |
| [pair26](icu/pair26.png) | 2 | 0.63 | 0.93 | 0.93 | 0.63 | 0.00 |
| [pair27](icu/pair27.png) | 3 | 0.80 | 0.77 | 0.67 | 0.57 | 0.13 |
| [pair28](icu/pair28.png) | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| [pair29](icu/pair29.png) | 3 | 0.29 | 0.85 | 0.47 | 0.47 | 0.47 |
| [pair30](icu/pair30.png) | 2 | 0.00 | 0.27 | 0.27 | 0.27 | 0.00 |
| [pair31](icu/pair31.png) | 3 | 0.43 | 0.79 | 0.82 | 0.82 | 0.00 |
| [pair32](icu/pair32.png) | 3 | 0.49 | 0.10 | 0.10 | 0.10 | 0.00 |
| [pair33](icu/pair33.png) | 2 | 0.52 | 0.67 | 0.00 | 0.00 | 0.00 |
| [pair34](icu/pair34.png) | 3 | 0.00 | 0.07 | 0.00 | 0.00 | 0.00 |
| [pair35](icu/pair35.png) | 4 | 0.20 | 0.00 | 0.00 | 0.00 | 0.20 |
| [pair36](icu/pair36.png) | 3 | 0.54 | 0.43 | 0.00 | 0.00 | 0.00 |
| [pair37](icu/pair37.png) | 6 | 0.08 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair38](icu/pair38.png) | 4 | 0.21 | 0.30 | 0.33 | 0.47 | 0.30 |
| [pair39](icu/pair39.png) | 4 | 0.72 | 0.58 | 0.68 | 0.58 | 0.68 |
| [pair40](icu/pair40.png) | 2 | 0.00 | 0.37 | 0.53 | 0.53 | 0.00 |
| [pair41](icu/pair41.png) | 3 | 0.00 | 0.00 | 0.23 | 0.23 | 0.00 |
| [pair42](icu/pair42.png) | 1 | 0.00 | 0.00 | 0.27 | 0.00 | 0.20 |
| [pair43](icu/pair43.png) | 3 | 0.50 | 0.50 | 0.50 | 0.50 | 0.20 |
| [pair44](icu/pair44.png) | 2 | 0.00 | 0.00 | 0.93 | 0.00 | 0.00 |
| [pair45](icu/pair45.png) | 2 | 1.00 | 0.57 | 0.00 | 0.00 | 0.00 |
| [pair46](icu/pair46.png) | 4 | 0.20 | 0.53 | 0.20 | 0.20 | 0.20 |
| [pair47](icu/pair47.png) | 3 | 0.67 | 0.13 | 0.13 | 0.13 | 0.00 |
| [pair48](icu/pair48.png) | 3 | 0.23 | 0.00 | 0.33 | 0.00 | 0.00 |
| [pair49](icu/pair49.png) | 3 | 0.33 | 0.29 | 0.28 | 0.36 | 0.00 |
| [pair50](icu/pair50.png) | 5 | 0.40 | 0.30 | 0.30 | 0.30 | 0.00 |
| [pair51](icu/pair51.png) | 2 | 0.93 | 0.48 | 0.53 | 0.93 | 0.00 |
| [pair52](icu/pair52.png) | 2 | 0.51 | 0.80 | 0.80 | 0.27 | 0.27 |
| [pair53](icu/pair53.png) | 2 | 0.67 | 0.75 | 0.57 | 0.57 | 0.53 |
| [pair54](icu/pair54.png) | 2 | 0.40 | 0.20 | 0.00 | 0.00 | 0.20 |
| [pair55](icu/pair55.png) | 3 | 0.47 | 0.40 | 0.47 | 0.40 | 0.40 |
| [pair56](icu/pair56.png) | 1 | 0.00 | 1.00 | 1.00 | 0.67 | 0.00 |
| [pair57](icu/pair57.png) | 4 | 0.13 | 0.40 | 0.00 | 0.00 | 0.40 |
| [pair58](icu/pair58.png) | 2 | 0.43 | 0.00 | 0.57 | 0.57 | 0.00 |
| [pair59](icu/pair59.png) | 4 | 0.40 | 0.00 | 0.30 | 0.00 | 0.00 |
| [pair60](icu/pair60.png) | 3 | 0.10 | 0.20 | 0.60 | 0.20 | 0.20 |
| [pair61](icu/pair61.png) | 6 | 0.00 | 0.13 | 0.13 | 0.13 | 0.00 |
| [pair62](icu/pair62.png) | 2 | 0.93 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair63](icu/pair63.png) | 4 | 0.70 | 0.70 | 0.56 | 0.56 | 0.43 |
| [pair64](icu/pair64.png) | 2 | 0.93 | 0.53 | 0.53 | 0.53 | 0.00 |
| [pair65](icu/pair65.png) | 4 | 0.20 | 0.13 | 0.20 | 0.20 | 0.20 |
| [pair66](icu/pair66.png) | 4 | 0.00 | 0.00 | 0.60 | 0.00 | 0.00 |
| [pair67](icu/pair67.png) | 3 | 0.40 | 0.33 | 0.57 | 0.57 | 0.33 |
| [pair68](icu/pair68.png) | 4 | 0.20 | 0.13 | 0.20 | 0.20 | 0.20 |
| [pair69](icu/pair69.png) | 1 | 0.65 | 0.93 | 0.65 | 0.70 | 0.93 |
| [pair70](icu/pair70.png) | 3 | 0.00 | 0.40 | 0.00 | 0.50 | 0.60 |
| [pair71](icu/pair71.png) | 4 | 0.00 | 0.49 | 0.00 | 0.37 | 0.67 |
| [pair72](icu/pair72.png) | 3 | 0.43 | 0.33 | 0.00 | 0.33 | 0.00 |
| [pair73](icu/pair73.png) | 3 | 0.53 | 0.40 | 0.40 | 0.40 | 0.20 |
| [pair74](icu/pair74.png) | 3 | 0.70 | 0.40 | 0.40 | 0.30 | 0.00 |
| [pair75](icu/pair75.png) | 3 | 0.63 | 0.43 | 0.18 | 0.23 | 0.00 |
| [pair76](icu/pair76.png) | 6 | 0.31 | 0.28 | 0.00 | 0.00 | 0.00 |
| [pair77](icu/pair77.png) | 3 | 0.00 | 0.35 | 0.35 | 0.35 | 0.00 |
| [pair78](icu/pair78.png) | 5 | 0.20 | 0.33 | 0.20 | 0.20 | 0.13 |
| [pair79](icu/pair79.png) | 3 | 0.33 | 0.27 | 0.13 | 0.13 | 0.13 |
| [pair80](icu/pair80.png) | 1 | 0.53 | 0.53 | 0.53 | 0.53 | 0.20 |
| [pair81](icu/pair81.png) | 3 | 0.72 | 0.67 | 0.00 | 0.23 | 0.00 |
| [pair82](icu/pair82.png) | 5 | 0.30 | 0.30 | 0.30 | 0.30 | 0.00 |
| [pair83](icu/pair83.png) | 1 | 1.00 | 1.00 | 0.87 | 0.93 | 0.57 |
| [pair84](icu/pair84.png) | 4 | 0.63 | 0.00 | 0.45 | 0.63 | 0.63 |
| [pair85](icu/pair85.png) | 3 | 0.77 | 0.67 | 0.00 | 0.00 | 0.00 |
| [pair86](icu/pair86.png) | 2 | 0.60 | 0.13 | 0.13 | 0.00 | 0.00 |
| [pair87](icu/pair87.png) | 3 | 0.00 | 0.62 | 0.62 | 0.67 | 0.00 |
| [pair88](icu/pair88.png) | 4 | 0.80 | 0.80 | 0.80 | 0.80 | 0.60 |
| [pair89](icu/pair89.png) | 2 | 0.00 | 0.20 | 0.27 | 0.27 | 0.00 |
| [pair90](icu/pair90.png) | 3 | 0.47 | 0.20 | 0.13 | 0.10 | 0.27 |
| [pair91](icu/pair91.png) | 3 | 0.96 | 0.60 | 0.92 | 0.92 | 0.37 |
| [pair92](icu/pair92.png) | 5 | 0.54 | 0.06 | 0.06 | 0.09 | 0.20 |
| [pair93](icu/pair93.png) | 2 | 0.74 | 0.67 | 0.00 | 0.47 | 0.00 |
| [pair94](icu/pair94.png) | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair95](icu/pair95.png) | 3 | 0.93 | 0.08 | 0.08 | 0.08 | 0.00 |
| [pair96](icu/pair96.png) | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |
| [pair97](icu/pair97.png) | 3 | 0.53 | 0.45 | 0.40 | 0.20 | 0.20 |
| [pair98](icu/pair98.png) | 5 | 0.63 | 0.08 | 0.00 | 0.00 | 0.00 |
| [pair99](icu/pair99.png) | 3 | 0.12 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair100](icu/pair100.png) | 2 | 0.87 | 0.28 | 0.32 | 0.48 | 0.37 |
