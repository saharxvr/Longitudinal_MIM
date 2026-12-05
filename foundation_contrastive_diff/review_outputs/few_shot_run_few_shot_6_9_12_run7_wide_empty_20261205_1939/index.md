# Few-shot review: run_few_shot_6_9_12_run7_wide_empty

ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result); the F1 to expect from a support format or n chosen on it is the cross-validated table of the support study. Consensus supports (>= 3 of 5) are the reference format.

Heads (best_<arm>.pt by synthetic selection score):

- dcama: epoch 14, selection score 0.615
- fsdiff: epoch 14, selection score 0.601
- memory: epoch 14, selection score 0.567
- none: epoch 14, selection score 0.205

## ICU-100: mean clinician F1

Supports: clinician consensus masks of other pairs (leave-group-out, 10 groups), 10 draws per n, pool 100 non-empty pairs. Scoring: |score| > 0.75, components > 250 px (512 scale), F1 averaged over the five clinicians. Arm A reference (earlier evaluation): one-to-many 0.510, one-to-one 0.475.

| predictor | n | one-to-many (draw mean +- SD) | 95% CI | draw ensemble | one-to-one legacy | one-to-many vs consensus |
|---|---|---|---|---|---|---|
| arm_a_supervised | 0 | 0.506 +- 0.000 | 0.445-0.563 | - | 0.470 | 0.511 |
| fsdiff | 1 | 0.346 +- 0.031 | 0.300-0.391 | 0.194 | 0.329 | 0.372 |
| fsdiff | 4 | 0.406 +- 0.020 | 0.355-0.458 | 0.374 | 0.389 | 0.418 |
| fsdiff | 16 | 0.445 +- 0.010 | 0.388-0.499 | 0.439 | 0.423 | 0.458 |
| fsdiff | 64 | 0.458 +- 0.007 | 0.402-0.513 | 0.461 | 0.438 | 0.479 |
| memory | 1 | 0.320 +- 0.020 | 0.277-0.361 | 0.191 | 0.307 | 0.364 |
| memory | 4 | 0.372 +- 0.022 | 0.322-0.423 | 0.314 | 0.359 | 0.399 |
| memory | 16 | 0.408 +- 0.017 | 0.350-0.464 | 0.385 | 0.392 | 0.429 |
| memory | 64 | 0.434 +- 0.005 | 0.375-0.492 | 0.427 | 0.419 | 0.447 |
| dcama | 1 | 0.321 +- 0.023 | 0.281-0.362 | 0.135 | 0.303 | 0.370 |
| dcama | 4 | 0.365 +- 0.017 | 0.313-0.418 | 0.306 | 0.347 | 0.398 |
| dcama | 16 | 0.410 +- 0.008 | 0.353-0.467 | 0.397 | 0.388 | 0.432 |
| dcama | 64 | 0.417 +- 0.006 | 0.356-0.476 | 0.414 | 0.395 | 0.427 |
| none | 0 | 0.155 +- 0.000 | 0.101-0.212 | - | 0.149 | 0.146 |
| fsdiff_n0 | 0 | 0.266 +- 0.000 | 0.204-0.326 | - | 0.256 | 0.291 |

Paired pair-bootstrap difference vs arm A (one-to-many, draw mean):

| predictor - arm A | n | difference | 95% CI |
|---|---|---|---|
| dcama | 1 | -0.185 | -0.237 to -0.130 |
| dcama | 4 | -0.141 | -0.196 to -0.083 |
| dcama | 16 | -0.096 | -0.156 to -0.033 |
| dcama | 64 | -0.089 | -0.152 to -0.021 |
| fsdiff | 1 | -0.160 | -0.211 to -0.108 |
| fsdiff | 4 | -0.100 | -0.155 to -0.044 |
| fsdiff | 16 | -0.061 | -0.121 to -0.002 |
| fsdiff | 64 | -0.048 | -0.108 to +0.015 |
| memory | 1 | -0.186 | -0.238 to -0.132 |
| memory | 4 | -0.134 | -0.189 to -0.077 |
| memory | 16 | -0.098 | -0.160 to -0.038 |
| memory | 64 | -0.071 | -0.135 to -0.008 |

![ICU F1 vs support size](icu_curves.png)

## Secondary: threshold chosen on synthetic validation (ICU at n = 16)

Per predictor, the threshold with the best one-to-many component F1 on the synthetic validation tasks (n = 16, ellipse supports and ellipse references, components > 250 px, task mean; ties go to 0.75). No ICU information is used; arm A is calibrated on its own validation families. Primary metric: the table above.

| predictor | chosen threshold | val F1 at chosen | val F1 at primary | ICU one-to-many at chosen (95% CI) | ICU at primary | vs arm A at chosen (95% CI) |
|---|---|---|---|---|---|---|
| dcama | 0.3 | 0.560 | 0.530 | 0.461 (0.417-0.508) | 0.410 | -0.020 (-0.072 to +0.039) |
| fsdiff | 0.4 | 0.539 | 0.526 | 0.495 (0.451-0.536) | 0.445 | +0.013 (-0.038 to +0.068) |
| fsdiff_n0 | 0.3 | 0.388 | 0.309 | 0.307 (0.249-0.366) | 0.266 | - |
| memory | 0.3 | 0.556 | 0.514 | 0.467 (0.418-0.514) | 0.408 | -0.015 (-0.071 to +0.044) |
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
| [pair1](icu/pair1.png) | 5 | 0.00 | 0.23 | 0.00 | 0.00 | 0.00 |
| [pair2](icu/pair2.png) | 4 | 0.65 | 0.55 | 0.08 | 0.08 | 0.00 |
| [pair3](icu/pair3.png) | 5 | 0.77 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair4](icu/pair4.png) | 7 | 0.28 | 0.60 | 0.48 | 0.60 | 0.00 |
| [pair5](icu/pair5.png) | 4 | 0.58 | 0.18 | 0.48 | 0.00 | 0.00 |
| [pair6](icu/pair6.png) | 3 | 0.13 | 0.67 | 0.47 | 0.87 | 0.00 |
| [pair7](icu/pair7.png) | 5 | 0.44 | 0.47 | 0.67 | 0.67 | 0.20 |
| [pair8](icu/pair8.png) | 4 | 0.87 | 0.93 | 0.93 | 0.93 | 0.00 |
| [pair9](icu/pair9.png) | 3 | 0.92 | 0.84 | 0.84 | 0.84 | 0.38 |
| [pair10](icu/pair10.png) | 4 | 0.00 | 0.62 | 0.62 | 0.62 | 0.00 |
| [pair11](icu/pair11.png) | 2 | 0.80 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair12](icu/pair12.png) | 5 | 0.40 | 0.40 | 0.13 | 0.13 | 0.40 |
| [pair13](icu/pair13.png) | 5 | 0.93 | 0.64 | 0.64 | 0.64 | 0.00 |
| [pair14](icu/pair14.png) | 3 | 0.13 | 0.40 | 0.20 | 0.40 | 0.20 |
| [pair15](icu/pair15.png) | 2 | 1.00 | 1.00 | 0.89 | 0.97 | 0.00 |
| [pair16](icu/pair16.png) | 4 | 0.58 | 0.53 | 0.53 | 0.53 | 0.20 |
| [pair17](icu/pair17.png) | 4 | 0.47 | 0.00 | 0.20 | 0.20 | 0.00 |
| [pair18](icu/pair18.png) | 5 | 0.15 | 0.08 | 0.08 | 0.08 | 0.00 |
| [pair19](icu/pair19.png) | 3 | 0.21 | 0.68 | 0.68 | 0.68 | 0.00 |
| [pair20](icu/pair20.png) | 2 | 0.75 | 0.70 | 0.00 | 0.70 | 0.00 |
| [pair21](icu/pair21.png) | 4 | 0.61 | 0.27 | 0.16 | 0.00 | 0.00 |
| [pair22](icu/pair22.png) | 4 | 0.56 | 0.41 | 0.73 | 0.63 | 0.00 |
| [pair23](icu/pair23.png) | 3 | 0.45 | 0.43 | 0.41 | 0.00 | 0.00 |
| [pair24](icu/pair24.png) | 1 | 0.00 | 1.00 | 0.33 | 1.00 | 0.00 |
| [pair25](icu/pair25.png) | 5 | 0.45 | 0.62 | 0.28 | 0.10 | 0.00 |
| [pair26](icu/pair26.png) | 2 | 0.63 | 0.93 | 0.93 | 0.63 | 0.00 |
| [pair27](icu/pair27.png) | 3 | 0.80 | 0.77 | 0.67 | 0.67 | 0.13 |
| [pair28](icu/pair28.png) | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| [pair29](icu/pair29.png) | 3 | 0.29 | 0.72 | 0.47 | 0.47 | 0.47 |
| [pair30](icu/pair30.png) | 2 | 0.00 | 0.27 | 0.27 | 0.27 | 0.00 |
| [pair31](icu/pair31.png) | 3 | 0.43 | 0.79 | 0.82 | 0.82 | 0.00 |
| [pair32](icu/pair32.png) | 3 | 0.49 | 0.10 | 0.10 | 0.10 | 0.00 |
| [pair33](icu/pair33.png) | 2 | 0.52 | 0.67 | 0.00 | 0.00 | 0.00 |
| [pair34](icu/pair34.png) | 3 | 0.00 | 0.07 | 0.00 | 0.00 | 0.00 |
| [pair35](icu/pair35.png) | 4 | 0.20 | 0.20 | 0.00 | 0.00 | 0.20 |
| [pair36](icu/pair36.png) | 3 | 0.54 | 0.43 | 0.00 | 0.00 | 0.00 |
| [pair37](icu/pair37.png) | 6 | 0.08 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair38](icu/pair38.png) | 4 | 0.21 | 0.30 | 0.47 | 0.47 | 0.30 |
| [pair39](icu/pair39.png) | 4 | 0.72 | 0.58 | 0.58 | 0.58 | 0.68 |
| [pair40](icu/pair40.png) | 2 | 0.00 | 0.37 | 0.53 | 0.53 | 0.00 |
| [pair41](icu/pair41.png) | 3 | 0.00 | 0.00 | 0.23 | 0.23 | 0.00 |
| [pair42](icu/pair42.png) | 1 | 0.00 | 0.00 | 0.37 | 0.37 | 0.20 |
| [pair43](icu/pair43.png) | 3 | 0.50 | 0.50 | 0.50 | 0.50 | 0.20 |
| [pair44](icu/pair44.png) | 2 | 0.00 | 0.00 | 0.63 | 0.00 | 0.00 |
| [pair45](icu/pair45.png) | 2 | 1.00 | 0.57 | 0.00 | 0.00 | 0.00 |
| [pair46](icu/pair46.png) | 4 | 0.20 | 0.53 | 0.20 | 0.20 | 0.20 |
| [pair47](icu/pair47.png) | 3 | 0.67 | 0.13 | 0.13 | 0.13 | 0.00 |
| [pair48](icu/pair48.png) | 3 | 0.23 | 0.00 | 0.33 | 0.00 | 0.00 |
| [pair49](icu/pair49.png) | 3 | 0.33 | 0.36 | 0.00 | 0.36 | 0.00 |
| [pair50](icu/pair50.png) | 5 | 0.40 | 0.10 | 0.20 | 0.30 | 0.00 |
| [pair51](icu/pair51.png) | 2 | 0.93 | 0.63 | 0.80 | 0.63 | 0.00 |
| [pair52](icu/pair52.png) | 2 | 0.51 | 0.80 | 0.80 | 0.27 | 0.27 |
| [pair53](icu/pair53.png) | 2 | 0.67 | 0.75 | 0.57 | 0.75 | 0.53 |
| [pair54](icu/pair54.png) | 2 | 0.40 | 0.20 | 0.00 | 0.00 | 0.20 |
| [pair55](icu/pair55.png) | 3 | 0.47 | 0.40 | 0.47 | 0.40 | 0.40 |
| [pair56](icu/pair56.png) | 1 | 0.00 | 1.00 | 0.00 | 1.00 | 0.00 |
| [pair57](icu/pair57.png) | 4 | 0.13 | 0.00 | 0.40 | 0.00 | 0.40 |
| [pair58](icu/pair58.png) | 2 | 0.43 | 0.57 | 0.00 | 0.57 | 0.00 |
| [pair59](icu/pair59.png) | 4 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair60](icu/pair60.png) | 3 | 0.10 | 0.20 | 0.60 | 0.20 | 0.20 |
| [pair61](icu/pair61.png) | 6 | 0.00 | 0.13 | 0.13 | 0.13 | 0.00 |
| [pair62](icu/pair62.png) | 2 | 0.93 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair63](icu/pair63.png) | 4 | 0.70 | 0.70 | 0.56 | 0.56 | 0.43 |
| [pair64](icu/pair64.png) | 2 | 0.93 | 0.53 | 0.53 | 0.53 | 0.00 |
| [pair65](icu/pair65.png) | 4 | 0.20 | 0.13 | 0.20 | 0.20 | 0.20 |
| [pair66](icu/pair66.png) | 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair67](icu/pair67.png) | 3 | 0.40 | 0.33 | 0.47 | 0.53 | 0.33 |
| [pair68](icu/pair68.png) | 4 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 |
| [pair69](icu/pair69.png) | 1 | 0.65 | 0.93 | 0.65 | 0.70 | 0.93 |
| [pair70](icu/pair70.png) | 3 | 0.00 | 0.27 | 0.00 | 0.71 | 0.60 |
| [pair71](icu/pair71.png) | 4 | 0.00 | 0.49 | 0.00 | 0.37 | 0.67 |
| [pair72](icu/pair72.png) | 3 | 0.43 | 0.33 | 0.00 | 0.33 | 0.00 |
| [pair73](icu/pair73.png) | 3 | 0.53 | 0.40 | 0.40 | 0.40 | 0.20 |
| [pair74](icu/pair74.png) | 3 | 0.70 | 0.40 | 0.40 | 0.30 | 0.00 |
| [pair75](icu/pair75.png) | 3 | 0.63 | 0.43 | 0.18 | 0.23 | 0.00 |
| [pair76](icu/pair76.png) | 6 | 0.31 | 0.30 | 0.00 | 0.00 | 0.00 |
| [pair77](icu/pair77.png) | 3 | 0.00 | 0.50 | 0.35 | 0.50 | 0.00 |
| [pair78](icu/pair78.png) | 5 | 0.20 | 0.20 | 0.20 | 0.20 | 0.13 |
| [pair79](icu/pair79.png) | 3 | 0.33 | 0.27 | 0.13 | 0.13 | 0.13 |
| [pair80](icu/pair80.png) | 1 | 0.53 | 0.53 | 0.53 | 0.53 | 0.20 |
| [pair81](icu/pair81.png) | 3 | 0.72 | 0.67 | 0.00 | 0.32 | 0.00 |
| [pair82](icu/pair82.png) | 5 | 0.30 | 0.30 | 0.30 | 0.30 | 0.00 |
| [pair83](icu/pair83.png) | 1 | 1.00 | 1.00 | 0.87 | 0.93 | 0.57 |
| [pair84](icu/pair84.png) | 4 | 0.63 | 0.00 | 0.63 | 0.63 | 0.63 |
| [pair85](icu/pair85.png) | 3 | 0.77 | 0.67 | 0.00 | 0.00 | 0.00 |
| [pair86](icu/pair86.png) | 2 | 0.60 | 0.33 | 0.13 | 0.00 | 0.00 |
| [pair87](icu/pair87.png) | 3 | 0.00 | 0.62 | 0.62 | 0.43 | 0.00 |
| [pair88](icu/pair88.png) | 4 | 0.80 | 0.80 | 0.80 | 0.80 | 0.60 |
| [pair89](icu/pair89.png) | 2 | 0.00 | 0.20 | 0.27 | 0.27 | 0.00 |
| [pair90](icu/pair90.png) | 3 | 0.47 | 0.20 | 0.20 | 0.27 | 0.27 |
| [pair91](icu/pair91.png) | 3 | 0.96 | 0.60 | 0.92 | 0.92 | 0.37 |
| [pair92](icu/pair92.png) | 5 | 0.54 | 0.06 | 0.06 | 0.09 | 0.20 |
| [pair93](icu/pair93.png) | 2 | 0.74 | 0.67 | 0.93 | 0.57 | 0.00 |
| [pair94](icu/pair94.png) | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair95](icu/pair95.png) | 3 | 0.93 | 0.07 | 0.08 | 0.08 | 0.00 |
| [pair96](icu/pair96.png) | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |
| [pair97](icu/pair97.png) | 3 | 0.53 | 0.45 | 0.20 | 0.20 | 0.20 |
| [pair98](icu/pair98.png) | 5 | 0.63 | 0.12 | 0.00 | 0.00 | 0.00 |
| [pair99](icu/pair99.png) | 3 | 0.12 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair100](icu/pair100.png) | 2 | 0.87 | 0.28 | 0.32 | 0.26 | 0.37 |
