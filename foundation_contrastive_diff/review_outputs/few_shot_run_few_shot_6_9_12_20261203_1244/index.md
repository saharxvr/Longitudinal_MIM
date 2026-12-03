# Few-shot review: run_few_shot_6_9_12

ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result); the F1 to expect from a support format or n chosen on it is the cross-validated table of the support study. Consensus supports (>= 3 of 5) are the reference format.

Heads (best_<arm>.pt by synthetic selection score):

- dcama: epoch 12, selection score 0.484
- fsdiff: epoch 22, selection score 0.485
- memory: epoch 16, selection score 0.493
- none: epoch 14, selection score 0.200

## ICU-100: mean clinician F1

Supports: clinician consensus masks of other pairs (leave-group-out, 10 groups), 10 draws per n, pool 100 non-empty pairs. Scoring: |score| > 0.75, components > 250 px (512 scale), F1 averaged over the five clinicians. Arm A reference (earlier evaluation): one-to-many 0.510, one-to-one 0.475.

| predictor | n | one-to-many (draw mean +- SD) | 95% CI | draw ensemble | one-to-one legacy | one-to-many vs consensus |
|---|---|---|---|---|---|---|
| arm_a_supervised | 0 | 0.506 +- 0.000 | 0.445-0.563 | - | 0.470 | 0.511 |
| dcama | 1 | 0.339 +- 0.015 | 0.302-0.376 | 0.283 | 0.320 | 0.444 |
| dcama | 4 | 0.379 +- 0.015 | 0.335-0.426 | 0.369 | 0.357 | 0.471 |
| dcama | 16 | 0.390 +- 0.009 | 0.342-0.440 | 0.388 | 0.369 | 0.468 |
| dcama | 64 | 0.388 +- 0.005 | 0.339-0.440 | 0.385 | 0.367 | 0.459 |
| fsdiff | 1 | 0.366 +- 0.015 | 0.330-0.403 | 0.343 | 0.340 | 0.469 |
| fsdiff | 4 | 0.403 +- 0.009 | 0.365-0.444 | 0.396 | 0.374 | 0.511 |
| fsdiff | 16 | 0.414 +- 0.008 | 0.372-0.457 | 0.410 | 0.386 | 0.515 |
| fsdiff | 64 | 0.423 +- 0.007 | 0.381-0.468 | 0.420 | 0.398 | 0.530 |
| memory | 1 | 0.374 +- 0.012 | 0.338-0.412 | 0.339 | 0.350 | 0.481 |
| memory | 4 | 0.409 +- 0.009 | 0.367-0.453 | 0.410 | 0.382 | 0.515 |
| memory | 16 | 0.419 +- 0.005 | 0.374-0.465 | 0.423 | 0.393 | 0.531 |
| memory | 64 | 0.422 +- 0.006 | 0.377-0.470 | 0.424 | 0.397 | 0.542 |
| none | 0 | 0.153 +- 0.000 | 0.101-0.209 | - | 0.140 | 0.197 |
| fsdiff_n0 | 0 | 0.291 +- 0.000 | 0.239-0.342 | - | 0.274 | 0.350 |

Paired pair-bootstrap difference vs arm A (one-to-many, draw mean):

| predictor - arm A | n | difference | 95% CI |
|---|---|---|---|
| dcama | 1 | -0.167 | -0.218 to -0.113 |
| dcama | 4 | -0.127 | -0.179 to -0.070 |
| dcama | 16 | -0.116 | -0.172 to -0.055 |
| dcama | 64 | -0.118 | -0.176 to -0.054 |
| fsdiff | 1 | -0.140 | -0.189 to -0.086 |
| fsdiff | 4 | -0.103 | -0.150 to -0.048 |
| fsdiff | 16 | -0.092 | -0.141 to -0.037 |
| fsdiff | 64 | -0.082 | -0.133 to -0.027 |
| memory | 1 | -0.132 | -0.183 to -0.078 |
| memory | 4 | -0.097 | -0.153 to -0.037 |
| memory | 16 | -0.087 | -0.147 to -0.024 |
| memory | 64 | -0.084 | -0.145 to -0.019 |

![ICU F1 vs support size](icu_curves.png)

## Secondary: threshold chosen on synthetic validation (ICU at n = 16)

Per predictor, the threshold with the best one-to-many component F1 on the synthetic validation tasks (n = 16, ellipse supports and ellipse references, components > 250 px, task mean; ties go to 0.75). No ICU information is used; arm A is calibrated on its own validation families. Primary metric: the table above.

| predictor | chosen threshold | val F1 at chosen | val F1 at primary | ICU one-to-many at chosen (95% CI) | ICU at primary | vs arm A at chosen (95% CI) |
|---|---|---|---|---|---|---|
| dcama | 0.7 | 0.494 | 0.489 | 0.396 (0.352-0.443) | 0.390 | -0.086 (-0.137 to -0.033) |
| fsdiff | 0.3 | 0.473 | 0.454 | 0.432 (0.397-0.467) | 0.414 | -0.050 (-0.100 to +0.001) |
| fsdiff_n0 | 0.3 | 0.380 | 0.356 | 0.314 (0.271-0.362) | 0.291 | - |
| memory | 0.7 | 0.476 | 0.465 | 0.429 (0.387-0.475) | 0.419 | -0.053 (-0.106 to +0.003) |
| none | 0.3 | 0.322 | 0.272 | 0.186 (0.143-0.232) | 0.153 | - |
| arm_a_supervised | 0.3 | 0.652 | 0.600 | 0.482 (0.430-0.536) | 0.506 | - |

## Synthetic validation (selection manifest, n = 16, first draw, 4 queries per task)

Mean signed Dice of the shown queries (|p| > 0.5 vs GT > 0.001); arm A was trained on these families.

| task | arm_a_supervised | dcama | fsdiff | memory | none |
|---|---|---|---|---|---|
| [consolidation|appearance](val/consolidation_appearance.png) | 0.37 | 0.56 | 0.47 | 0.50 | 0.34 |
| [consolidation|disappearance](val/consolidation_disappearance.png) | 0.49 | 0.43 | 0.61 | 0.51 | 0.26 |
| [fluid_overload|appearance](val/fluid_overload_appearance.png) | 0.43 | 0.37 | 0.37 | 0.44 | 0.00 |
| [fluid_overload|disappearance](val/fluid_overload_disappearance.png) | 0.90 | 0.79 | 0.77 | 0.75 | 0.23 |
| [pleural_effusion|appearance](val/pleural_effusion_appearance.png) | 0.37 | 0.35 | 0.39 | 0.41 | 0.02 |
| [pleural_effusion|disappearance](val/pleural_effusion_disappearance.png) | 0.88 | 0.47 | 0.52 | 0.36 | 0.03 |
| [pneumothorax|appearance](val/pneumothorax_appearance.png) | 0.62 | 0.11 | 0.08 | 0.08 | 0.00 |
| [pneumothorax|disappearance](val/pneumothorax_disappearance.png) | 0.82 | 0.27 | 0.15 | 0.12 | 0.02 |

## ICU pairs (maps at n = 16; per-pair one-to-many F1, mean of readers)

| pair | consensus components | arm_a_supervised | dcama | fsdiff | memory | none |
|---|---|---|---|---|---|---|
| [pair1](icu/pair1.png) | 5 | 0.00 | 0.13 | 0.33 | 0.33 | 0.00 |
| [pair2](icu/pair2.png) | 4 | 0.65 | 0.00 | 0.55 | 0.48 | 0.23 |
| [pair3](icu/pair3.png) | 5 | 0.77 | 0.41 | 0.48 | 0.45 | 0.00 |
| [pair4](icu/pair4.png) | 7 | 0.28 | 0.77 | 0.60 | 0.72 | 0.21 |
| [pair5](icu/pair5.png) | 4 | 0.58 | 0.49 | 0.58 | 0.58 | 0.00 |
| [pair6](icu/pair6.png) | 3 | 0.13 | 0.36 | 0.00 | 0.67 | 0.00 |
| [pair7](icu/pair7.png) | 5 | 0.44 | 0.67 | 0.13 | 0.57 | 0.00 |
| [pair8](icu/pair8.png) | 4 | 0.87 | 0.75 | 0.51 | 0.53 | 0.52 |
| [pair9](icu/pair9.png) | 3 | 0.92 | 0.84 | 0.84 | 0.68 | 0.00 |
| [pair10](icu/pair10.png) | 4 | 0.00 | 0.53 | 0.62 | 0.43 | 0.00 |
| [pair11](icu/pair11.png) | 2 | 0.80 | 0.00 | 0.58 | 0.58 | 0.00 |
| [pair12](icu/pair12.png) | 5 | 0.40 | 0.13 | 0.16 | 0.13 | 0.13 |
| [pair13](icu/pair13.png) | 5 | 0.93 | 0.90 | 0.77 | 0.74 | 0.00 |
| [pair14](icu/pair14.png) | 3 | 0.13 | 0.27 | 0.27 | 0.27 | 0.20 |
| [pair15](icu/pair15.png) | 2 | 1.00 | 0.81 | 1.00 | 1.00 | 0.49 |
| [pair16](icu/pair16.png) | 4 | 0.58 | 0.43 | 0.51 | 0.48 | 0.00 |
| [pair17](icu/pair17.png) | 4 | 0.47 | 0.00 | 0.23 | 0.39 | 0.00 |
| [pair18](icu/pair18.png) | 5 | 0.15 | 0.08 | 0.15 | 0.31 | 0.00 |
| [pair19](icu/pair19.png) | 3 | 0.21 | 0.35 | 0.21 | 0.70 | 0.00 |
| [pair20](icu/pair20.png) | 2 | 0.75 | 0.80 | 0.60 | 0.67 | 0.00 |
| [pair21](icu/pair21.png) | 4 | 0.61 | 0.28 | 0.24 | 0.36 | 0.00 |
| [pair22](icu/pair22.png) | 4 | 0.56 | 0.00 | 0.67 | 0.60 | 0.10 |
| [pair23](icu/pair23.png) | 3 | 0.45 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair24](icu/pair24.png) | 1 | 0.00 | 0.68 | 0.00 | 0.68 | 0.00 |
| [pair25](icu/pair25.png) | 5 | 0.45 | 0.62 | 0.62 | 0.62 | 0.00 |
| [pair26](icu/pair26.png) | 2 | 0.63 | 0.93 | 0.39 | 0.48 | 0.00 |
| [pair27](icu/pair27.png) | 3 | 0.80 | 0.57 | 0.52 | 0.44 | 0.00 |
| [pair28](icu/pair28.png) | 2 | 1.00 | 0.80 | 0.67 | 0.80 | 1.00 |
| [pair29](icu/pair29.png) | 3 | 0.29 | 0.85 | 0.62 | 0.72 | 0.36 |
| [pair30](icu/pair30.png) | 2 | 0.00 | 0.27 | 0.33 | 0.20 | 0.00 |
| [pair31](icu/pair31.png) | 3 | 0.43 | 0.10 | 0.51 | 0.62 | 0.00 |
| [pair32](icu/pair32.png) | 3 | 0.49 | 0.17 | 0.45 | 0.39 | 0.00 |
| [pair33](icu/pair33.png) | 2 | 0.52 | 0.47 | 0.19 | 0.25 | 0.00 |
| [pair34](icu/pair34.png) | 3 | 0.00 | 0.66 | 0.16 | 0.35 | 0.00 |
| [pair35](icu/pair35.png) | 4 | 0.20 | 0.13 | 0.13 | 0.13 | 0.20 |
| [pair36](icu/pair36.png) | 3 | 0.54 | 0.25 | 0.35 | 0.00 | 0.00 |
| [pair37](icu/pair37.png) | 6 | 0.08 | 0.10 | 0.10 | 0.00 | 0.20 |
| [pair38](icu/pair38.png) | 4 | 0.21 | 0.43 | 0.31 | 0.30 | 0.43 |
| [pair39](icu/pair39.png) | 4 | 0.72 | 0.68 | 0.57 | 0.72 | 0.68 |
| [pair40](icu/pair40.png) | 2 | 0.00 | 0.20 | 0.45 | 0.60 | 0.00 |
| [pair41](icu/pair41.png) | 3 | 0.00 | 0.66 | 0.00 | 0.16 | 0.00 |
| [pair42](icu/pair42.png) | 1 | 0.00 | 0.34 | 0.42 | 0.55 | 0.00 |
| [pair43](icu/pair43.png) | 3 | 0.50 | 0.56 | 0.56 | 0.42 | 0.08 |
| [pair44](icu/pair44.png) | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair45](icu/pair45.png) | 2 | 1.00 | 0.57 | 0.77 | 0.00 | 0.00 |
| [pair46](icu/pair46.png) | 4 | 0.20 | 0.00 | 0.27 | 0.13 | 0.20 |
| [pair47](icu/pair47.png) | 3 | 0.67 | 0.13 | 0.67 | 0.13 | 0.13 |
| [pair48](icu/pair48.png) | 3 | 0.23 | 0.00 | 0.18 | 0.50 | 0.00 |
| [pair49](icu/pair49.png) | 3 | 0.33 | 0.29 | 0.40 | 0.29 | 0.00 |
| [pair50](icu/pair50.png) | 5 | 0.40 | 0.30 | 0.30 | 0.20 | 0.00 |
| [pair51](icu/pair51.png) | 2 | 0.93 | 0.27 | 0.63 | 0.63 | 0.80 |
| [pair52](icu/pair52.png) | 2 | 0.51 | 0.69 | 0.80 | 0.54 | 0.13 |
| [pair53](icu/pair53.png) | 2 | 0.67 | 0.57 | 0.46 | 0.46 | 0.55 |
| [pair54](icu/pair54.png) | 2 | 0.40 | 0.20 | 0.00 | 0.08 | 0.00 |
| [pair55](icu/pair55.png) | 3 | 0.47 | 0.43 | 0.40 | 0.40 | 0.40 |
| [pair56](icu/pair56.png) | 1 | 0.00 | 0.50 | 0.67 | 0.50 | 0.00 |
| [pair57](icu/pair57.png) | 4 | 0.13 | 0.10 | 0.23 | 0.23 | 0.00 |
| [pair58](icu/pair58.png) | 2 | 0.43 | 0.00 | 0.60 | 0.65 | 0.00 |
| [pair59](icu/pair59.png) | 4 | 0.40 | 0.00 | 0.20 | 0.17 | 0.00 |
| [pair60](icu/pair60.png) | 3 | 0.10 | 0.00 | 0.00 | 0.35 | 0.00 |
| [pair61](icu/pair61.png) | 6 | 0.00 | 0.10 | 0.33 | 0.17 | 0.17 |
| [pair62](icu/pair62.png) | 2 | 0.93 | 0.00 | 0.48 | 0.00 | 0.00 |
| [pair63](icu/pair63.png) | 4 | 0.70 | 0.30 | 0.22 | 0.53 | 0.35 |
| [pair64](icu/pair64.png) | 2 | 0.93 | 0.83 | 0.53 | 0.32 | 0.00 |
| [pair65](icu/pair65.png) | 4 | 0.20 | 0.08 | 0.08 | 0.13 | 0.20 |
| [pair66](icu/pair66.png) | 4 | 0.00 | 0.60 | 0.43 | 0.00 | 0.00 |
| [pair67](icu/pair67.png) | 3 | 0.40 | 0.57 | 0.36 | 0.44 | 0.33 |
| [pair68](icu/pair68.png) | 4 | 0.20 | 0.17 | 0.13 | 0.26 | 0.00 |
| [pair69](icu/pair69.png) | 1 | 0.65 | 0.50 | 0.41 | 0.50 | 0.46 |
| [pair70](icu/pair70.png) | 3 | 0.00 | 0.28 | 0.42 | 0.85 | 0.00 |
| [pair71](icu/pair71.png) | 4 | 0.00 | 0.36 | 0.43 | 0.69 | 0.31 |
| [pair72](icu/pair72.png) | 3 | 0.43 | 0.36 | 0.33 | 0.33 | 0.00 |
| [pair73](icu/pair73.png) | 3 | 0.53 | 0.20 | 0.28 | 0.28 | 0.20 |
| [pair74](icu/pair74.png) | 3 | 0.70 | 0.40 | 0.40 | 0.24 | 0.00 |
| [pair75](icu/pair75.png) | 3 | 0.63 | 0.18 | 0.48 | 0.31 | 0.53 |
| [pair76](icu/pair76.png) | 6 | 0.31 | 0.35 | 0.28 | 0.10 | 0.00 |
| [pair77](icu/pair77.png) | 3 | 0.00 | 0.50 | 0.35 | 0.00 | 0.00 |
| [pair78](icu/pair78.png) | 5 | 0.20 | 0.20 | 0.25 | 0.27 | 0.00 |
| [pair79](icu/pair79.png) | 3 | 0.33 | 0.27 | 0.27 | 0.27 | 0.13 |
| [pair80](icu/pair80.png) | 1 | 0.53 | 0.60 | 0.53 | 0.44 | 0.20 |
| [pair81](icu/pair81.png) | 3 | 0.72 | 0.00 | 0.30 | 0.53 | 0.00 |
| [pair82](icu/pair82.png) | 5 | 0.30 | 0.20 | 0.48 | 0.42 | 0.08 |
| [pair83](icu/pair83.png) | 1 | 1.00 | 0.93 | 1.00 | 1.00 | 0.27 |
| [pair84](icu/pair84.png) | 4 | 0.63 | 0.35 | 0.00 | 0.58 | 0.13 |
| [pair85](icu/pair85.png) | 3 | 0.77 | 0.80 | 0.90 | 0.82 | 0.10 |
| [pair86](icu/pair86.png) | 2 | 0.60 | 0.23 | 0.23 | 0.18 | 0.00 |
| [pair87](icu/pair87.png) | 3 | 0.00 | 0.57 | 0.67 | 0.62 | 0.00 |
| [pair88](icu/pair88.png) | 4 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 |
| [pair89](icu/pair89.png) | 2 | 0.00 | 0.08 | 0.00 | 0.12 | 0.00 |
| [pair90](icu/pair90.png) | 3 | 0.47 | 0.30 | 0.08 | 0.28 | 0.00 |
| [pair91](icu/pair91.png) | 3 | 0.96 | 0.60 | 0.67 | 0.63 | 0.00 |
| [pair92](icu/pair92.png) | 5 | 0.54 | 0.32 | 0.39 | 0.51 | 0.00 |
| [pair93](icu/pair93.png) | 2 | 0.74 | 0.80 | 0.61 | 0.67 | 0.00 |
| [pair94](icu/pair94.png) | 3 | 0.00 | 0.00 | 0.00 | 0.13 | 0.00 |
| [pair95](icu/pair95.png) | 3 | 0.93 | 0.08 | 0.08 | 0.08 | 0.00 |
| [pair96](icu/pair96.png) | 2 | 1.00 | 0.80 | 0.69 | 1.00 | 0.58 |
| [pair97](icu/pair97.png) | 3 | 0.53 | 0.18 | 0.23 | 0.37 | 0.00 |
| [pair98](icu/pair98.png) | 5 | 0.63 | 0.12 | 0.51 | 0.00 | 0.00 |
| [pair99](icu/pair99.png) | 3 | 0.12 | 0.13 | 0.08 | 0.10 | 0.10 |
| [pair100](icu/pair100.png) | 2 | 0.87 | 0.28 | 0.23 | 0.28 | 0.37 |
