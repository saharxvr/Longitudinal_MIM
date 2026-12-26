# Few-shot review: run_few_shot_6_9_12_run7_current

ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result); the F1 to expect from a support format or n chosen on it is the cross-validated table of the support study. Consensus supports (>= 3 of 5) are the reference format.

Heads (best_<arm>.pt by synthetic selection score):

- fsdiff: epoch 15, selection score 0.617

## ICU-100: mean clinician F1

Supports: clinician consensus masks of other patients' pairs (leave-group-out, 10 groups of patients), 10 draws per n, pool 88 non-empty pairs. Scoring: |score| > 0.75, components > 250 px (512 scale), F1 averaged over the five clinicians. Arm A reference (earlier evaluation): one-to-many 0.510, one-to-one 0.475.

| predictor | n | one-to-many (draw mean +- SD) | 95% CI | draw ensemble | one-to-one legacy | one-to-many vs consensus |
|---|---|---|---|---|---|---|
| arm_a_supervised | 0 | 0.506 +- 0.000 | 0.445-0.563 | - | 0.470 | 0.519 |
| fsdiff | 1 | 0.249 +- 0.055 | 0.202-0.297 | 0.165 | 0.239 | 0.256 |
| fsdiff | 4 | 0.313 +- 0.027 | 0.257-0.371 | 0.256 | 0.302 | 0.318 |
| fsdiff | 16 | 0.359 +- 0.016 | 0.294-0.424 | 0.334 | 0.344 | 0.379 |
| fsdiff | 64 | 0.372 +- 0.004 | 0.302-0.440 | 0.369 | 0.358 | 0.394 |
| fsdiff_n0 | 0 | 0.326 +- 0.000 | 0.263-0.388 | - | 0.312 | 0.335 |
| training_free_knn | 1 | 0.065 +- 0.044 | 0.048-0.084 | 0.000 | 0.061 | 0.077 |
| training_free_knn | 4 | 0.059 +- 0.028 | 0.034-0.086 | 0.000 | 0.056 | 0.069 |
| training_free_knn | 16 | 0.022 +- 0.015 | 0.008-0.038 | 0.000 | 0.021 | 0.028 |
| training_free_knn | 64 | 0.012 +- 0.007 | 0.000-0.029 | 0.000 | 0.012 | 0.018 |
| training_free_prototype | 1 | 0.128 +- 0.016 | 0.119-0.138 | 0.062 | 0.106 | 0.101 |
| training_free_prototype | 4 | 0.147 +- 0.006 | 0.137-0.158 | 0.227 | 0.126 | 0.115 |
| training_free_prototype | 16 | 0.153 +- 0.003 | 0.144-0.164 | 0.168 | 0.133 | 0.124 |
| training_free_prototype | 64 | 0.158 +- 0.002 | 0.148-0.170 | 0.163 | 0.139 | 0.129 |

Paired pair-bootstrap difference vs arm A (one-to-many, draw mean):

| predictor - arm A | n | difference | 95% CI |
|---|---|---|---|
| fsdiff | 1 | -0.257 | -0.317 to -0.197 |
| fsdiff | 4 | -0.193 | -0.252 to -0.132 |
| fsdiff | 16 | -0.147 | -0.216 to -0.078 |
| fsdiff | 64 | -0.134 | -0.204 to -0.063 |
| training_free_prototype | 1 | -0.378 | -0.433 to -0.317 |
| training_free_prototype | 4 | -0.359 | -0.412 to -0.302 |
| training_free_prototype | 16 | -0.353 | -0.406 to -0.295 |
| training_free_prototype | 64 | -0.348 | -0.400 to -0.290 |
| training_free_knn | 1 | -0.441 | -0.497 to -0.384 |
| training_free_knn | 4 | -0.447 | -0.503 to -0.388 |
| training_free_knn | 16 | -0.484 | -0.540 to -0.425 |
| training_free_knn | 64 | -0.494 | -0.551 to -0.432 |

![ICU F1 vs support size](icu_curves.png)

## Secondary: threshold chosen on synthetic validation (ICU at n = 16)

Per predictor, the threshold with the best one-to-many component F1 on the synthetic validation tasks (n = 16, ellipse supports and ellipse references, components > 250 px, task mean; ties go to 0.75). No ICU information is used; arm A is calibrated on its own validation families. Primary metric: the table above.

| predictor | chosen threshold | val F1 at chosen | val F1 at primary | ICU one-to-many at chosen (95% CI) | ICU at primary | vs arm A at chosen (95% CI) |
|---|---|---|---|---|---|---|
| fsdiff | 0.7 | 0.547 | 0.543 | 0.367 (0.302-0.431) | 0.359 | -0.114 (-0.183 to -0.045) |
| fsdiff_n0 | 0.4 | 0.414 | 0.360 | 0.347 (0.294-0.398) | 0.326 | - |
| arm_a_supervised | 0.3 | 0.652 | 0.600 | 0.482 (0.430-0.536) | 0.506 | - |

## Synthetic validation (selection manifest, n = 16, first draw, 4 queries per task)

Mean signed Dice of the shown queries (|p| > 0.5 vs GT > 0.001); arm A was trained on these families.

| task | arm_a_supervised | fsdiff |
|---|---|---|
| [consolidation|appearance](val/consolidation_appearance.png) | 0.37 | 0.68 |
| [consolidation|disappearance](val/consolidation_disappearance.png) | 0.49 | 0.63 |
| [fluid_overload|appearance](val/fluid_overload_appearance.png) | 0.43 | 0.39 |
| [fluid_overload|disappearance](val/fluid_overload_disappearance.png) | 0.90 | 0.82 |
| [pleural_effusion|appearance](val/pleural_effusion_appearance.png) | 0.37 | 0.49 |
| [pleural_effusion|disappearance](val/pleural_effusion_disappearance.png) | 0.88 | 0.61 |
| [pneumothorax|appearance](val/pneumothorax_appearance.png) | 0.62 | 0.33 |
| [pneumothorax|disappearance](val/pneumothorax_disappearance.png) | 0.82 | 0.58 |

## ICU pairs (maps at n = 16; per-pair one-to-many F1, mean of readers)

| pair | consensus components | arm_a_supervised | fsdiff |
|---|---|---|---|
| [pair1](icu/pair1.png) | 1 | 0.00 | 0.00 |
| [pair2](icu/pair2.png) | 2 | 0.65 | 0.00 |
| [pair3](icu/pair3.png) | 1 | 0.77 | 0.00 |
| [pair4](icu/pair4.png) | 3 | 0.28 | 0.48 |
| [pair5](icu/pair5.png) | 3 | 0.58 | 0.00 |
| [pair6](icu/pair6.png) | 1 | 0.13 | 0.00 |
| [pair7](icu/pair7.png) | 1 | 0.44 | 0.00 |
| [pair8](icu/pair8.png) | 2 | 0.87 | 0.93 |
| [pair9](icu/pair9.png) | 2 | 0.92 | 0.84 |
| [pair10](icu/pair10.png) | 1 | 0.00 | 0.62 |
| [pair11](icu/pair11.png) | 2 | 0.80 | 0.00 |
| [pair12](icu/pair12.png) | 0 | 0.40 | 0.40 |
| [pair13](icu/pair13.png) | 2 | 0.93 | 0.87 |
| [pair14](icu/pair14.png) | 0 | 0.13 | 0.20 |
| [pair15](icu/pair15.png) | 2 | 1.00 | 0.78 |
| [pair16](icu/pair16.png) | 1 | 0.58 | 0.13 |
| [pair17](icu/pair17.png) | 2 | 0.47 | 0.00 |
| [pair18](icu/pair18.png) | 2 | 0.15 | 0.08 |
| [pair19](icu/pair19.png) | 1 | 0.21 | 0.00 |
| [pair20](icu/pair20.png) | 2 | 0.75 | 0.00 |
| [pair21](icu/pair21.png) | 4 | 0.61 | 0.00 |
| [pair22](icu/pair22.png) | 3 | 0.56 | 0.23 |
| [pair23](icu/pair23.png) | 2 | 0.45 | 0.00 |
| [pair24](icu/pair24.png) | 3 | 0.00 | 0.00 |
| [pair25](icu/pair25.png) | 1 | 0.45 | 0.57 |
| [pair26](icu/pair26.png) | 1 | 0.63 | 0.93 |
| [pair27](icu/pair27.png) | 1 | 0.80 | 0.00 |
| [pair28](icu/pair28.png) | 2 | 1.00 | 1.00 |
| [pair29](icu/pair29.png) | 2 | 0.29 | 0.83 |
| [pair30](icu/pair30.png) | 1 | 0.00 | 0.27 |
| [pair31](icu/pair31.png) | 1 | 0.43 | 0.67 |
| [pair32](icu/pair32.png) | 2 | 0.49 | 0.10 |
| [pair33](icu/pair33.png) | 3 | 0.52 | 0.00 |
| [pair34](icu/pair34.png) | 1 | 0.00 | 0.00 |
| [pair35](icu/pair35.png) | 0 | 0.20 | 0.20 |
| [pair36](icu/pair36.png) | 2 | 0.54 | 0.00 |
| [pair37](icu/pair37.png) | 0 | 0.08 | 0.00 |
| [pair38](icu/pair38.png) | 0 | 0.21 | 0.30 |
| [pair39](icu/pair39.png) | 2 | 0.72 | 0.72 |
| [pair40](icu/pair40.png) | 2 | 0.00 | 0.00 |
| [pair41](icu/pair41.png) | 1 | 0.00 | 0.76 |
| [pair42](icu/pair42.png) | 2 | 0.00 | 0.00 |
| [pair43](icu/pair43.png) | 1 | 0.50 | 0.50 |
| [pair44](icu/pair44.png) | 1 | 0.00 | 0.93 |
| [pair45](icu/pair45.png) | 1 | 1.00 | 0.00 |
| [pair46](icu/pair46.png) | 1 | 0.20 | 0.00 |
| [pair47](icu/pair47.png) | 2 | 0.67 | 0.13 |
| [pair48](icu/pair48.png) | 0 | 0.23 | 0.00 |
| [pair49](icu/pair49.png) | 2 | 0.33 | 0.36 |
| [pair50](icu/pair50.png) | 0 | 0.40 | 0.00 |
| [pair51](icu/pair51.png) | 1 | 0.93 | 0.00 |
| [pair52](icu/pair52.png) | 1 | 0.51 | 0.27 |
| [pair53](icu/pair53.png) | 2 | 0.67 | 0.75 |
| [pair54](icu/pair54.png) | 0 | 0.40 | 0.20 |
| [pair55](icu/pair55.png) | 1 | 0.47 | 0.40 |
| [pair56](icu/pair56.png) | 1 | 0.00 | 1.00 |
| [pair57](icu/pair57.png) | 0 | 0.13 | 0.40 |
| [pair58](icu/pair58.png) | 4 | 0.43 | 0.00 |
| [pair59](icu/pair59.png) | 1 | 0.40 | 0.00 |
| [pair60](icu/pair60.png) | 1 | 0.10 | 0.20 |
| [pair61](icu/pair61.png) | 1 | 0.00 | 0.13 |
| [pair62](icu/pair62.png) | 1 | 0.93 | 0.00 |
| [pair63](icu/pair63.png) | 1 | 0.70 | 0.56 |
| [pair64](icu/pair64.png) | 2 | 0.93 | 0.53 |
| [pair65](icu/pair65.png) | 2 | 0.20 | 0.20 |
| [pair66](icu/pair66.png) | 1 | 0.00 | 0.60 |
| [pair67](icu/pair67.png) | 1 | 0.40 | 0.33 |
| [pair68](icu/pair68.png) | 0 | 0.20 | 0.20 |
| [pair69](icu/pair69.png) | 1 | 0.65 | 0.93 |
| [pair70](icu/pair70.png) | 2 | 0.00 | 0.00 |
| [pair71](icu/pair71.png) | 4 | 0.00 | 0.00 |
| [pair72](icu/pair72.png) | 2 | 0.43 | 0.00 |
| [pair73](icu/pair73.png) | 0 | 0.53 | 0.20 |
| [pair74](icu/pair74.png) | 2 | 0.70 | 0.00 |
| [pair75](icu/pair75.png) | 2 | 0.63 | 0.13 |
| [pair76](icu/pair76.png) | 2 | 0.31 | 0.00 |
| [pair77](icu/pair77.png) | 1 | 0.00 | 0.50 |
| [pair78](icu/pair78.png) | 0 | 0.20 | 0.20 |
| [pair79](icu/pair79.png) | 2 | 0.33 | 0.13 |
| [pair80](icu/pair80.png) | 1 | 0.53 | 0.53 |
| [pair81](icu/pair81.png) | 2 | 0.72 | 0.00 |
| [pair82](icu/pair82.png) | 1 | 0.30 | 0.30 |
| [pair83](icu/pair83.png) | 1 | 1.00 | 0.87 |
| [pair84](icu/pair84.png) | 1 | 0.63 | 0.63 |
| [pair85](icu/pair85.png) | 1 | 0.77 | 0.00 |
| [pair86](icu/pair86.png) | 1 | 0.60 | 0.00 |
| [pair87](icu/pair87.png) | 1 | 0.00 | 0.60 |
| [pair88](icu/pair88.png) | 1 | 0.80 | 0.80 |
| [pair89](icu/pair89.png) | 1 | 0.00 | 0.00 |
| [pair90](icu/pair90.png) | 1 | 0.47 | 0.20 |
| [pair91](icu/pair91.png) | 3 | 0.96 | 0.60 |
| [pair92](icu/pair92.png) | 1 | 0.54 | 0.00 |
| [pair93](icu/pair93.png) | 1 | 0.74 | 0.00 |
| [pair94](icu/pair94.png) | 1 | 0.00 | 0.00 |
| [pair95](icu/pair95.png) | 2 | 0.93 | 0.08 |
| [pair96](icu/pair96.png) | 2 | 1.00 | 1.00 |
| [pair97](icu/pair97.png) | 2 | 0.53 | 0.20 |
| [pair98](icu/pair98.png) | 2 | 0.63 | 0.00 |
| [pair99](icu/pair99.png) | 1 | 0.12 | 0.00 |
| [pair100](icu/pair100.png) | 2 | 0.87 | 0.37 |
