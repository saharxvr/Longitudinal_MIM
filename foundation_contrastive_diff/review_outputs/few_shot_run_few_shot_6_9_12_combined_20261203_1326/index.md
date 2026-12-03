# Few-shot review: run_few_shot_6_9_12_combined

ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result); the F1 to expect from a support format or n chosen on it is the cross-validated table of the support study. Consensus supports (>= 3 of 5) are the reference format.

Heads (best_<arm>.pt by synthetic selection score):

- dcama_continuous: epoch 15, selection score 0.545
- dcama_mixed: epoch 15, selection score 0.553
- fsdiff_mixed: epoch 12, selection score 0.462
- none_boolean: epoch 7, selection score 0.213

## ICU-100: mean clinician F1

Supports: clinician consensus masks of other pairs (leave-group-out, 10 groups), 10 draws per n, pool 100 non-empty pairs. Scoring: |score| > 0.75, components > 250 px (512 scale), F1 averaged over the five clinicians. Arm A reference (earlier evaluation): one-to-many 0.510, one-to-one 0.475.

| predictor | n | one-to-many (draw mean +- SD) | 95% CI | draw ensemble | one-to-one legacy | one-to-many vs consensus |
|---|---|---|---|---|---|---|
| arm_a_supervised | 0 | 0.506 +- 0.000 | 0.445-0.563 | - | 0.470 | 0.511 |
| dcama_continuous | 1 | 0.341 +- 0.013 | 0.310-0.373 | 0.158 | 0.320 | 0.449 |
| dcama_continuous | 4 | 0.356 +- 0.017 | 0.318-0.394 | 0.300 | 0.336 | 0.470 |
| dcama_continuous | 16 | 0.363 +- 0.011 | 0.319-0.408 | 0.334 | 0.343 | 0.468 |
| dcama_continuous | 64 | 0.363 +- 0.007 | 0.318-0.411 | 0.354 | 0.343 | 0.478 |
| dcama_mixed | 1 | 0.304 +- 0.010 | 0.270-0.339 | 0.181 | 0.285 | 0.409 |
| dcama_mixed | 4 | 0.322 +- 0.010 | 0.281-0.364 | 0.290 | 0.299 | 0.442 |
| dcama_mixed | 16 | 0.339 +- 0.009 | 0.294-0.387 | 0.327 | 0.316 | 0.469 |
| dcama_mixed | 64 | 0.330 +- 0.003 | 0.284-0.379 | 0.324 | 0.308 | 0.467 |
| fsdiff_mixed | 1 | 0.297 +- 0.011 | 0.259-0.337 | 0.165 | 0.281 | 0.398 |
| fsdiff_mixed | 4 | 0.313 +- 0.008 | 0.270-0.356 | 0.285 | 0.295 | 0.427 |
| fsdiff_mixed | 16 | 0.343 +- 0.008 | 0.298-0.391 | 0.340 | 0.322 | 0.444 |
| fsdiff_mixed | 64 | 0.351 +- 0.003 | 0.307-0.398 | 0.352 | 0.329 | 0.454 |
| none_boolean | 0 | 0.174 +- 0.000 | 0.121-0.232 | - | 0.169 | 0.196 |
| fsdiff_mixed_n0 | 0 | 0.176 +- 0.000 | 0.112-0.245 | - | 0.162 | 0.200 |

Paired pair-bootstrap difference vs arm A (one-to-many, draw mean):

| predictor - arm A | n | difference | 95% CI |
|---|---|---|---|
| dcama_continuous | 1 | -0.165 | -0.216 to -0.115 |
| dcama_continuous | 4 | -0.150 | -0.201 to -0.093 |
| dcama_continuous | 16 | -0.143 | -0.199 to -0.083 |
| dcama_continuous | 64 | -0.143 | -0.200 to -0.084 |
| dcama_mixed | 1 | -0.202 | -0.251 to -0.151 |
| dcama_mixed | 4 | -0.184 | -0.236 to -0.128 |
| dcama_mixed | 16 | -0.167 | -0.221 to -0.109 |
| dcama_mixed | 64 | -0.176 | -0.232 to -0.116 |
| fsdiff_mixed | 1 | -0.209 | -0.266 to -0.149 |
| fsdiff_mixed | 4 | -0.193 | -0.257 to -0.128 |
| fsdiff_mixed | 16 | -0.163 | -0.229 to -0.092 |
| fsdiff_mixed | 64 | -0.155 | -0.221 to -0.083 |

![ICU F1 vs support size](icu_curves.png)

## Secondary: threshold chosen on synthetic validation (ICU at n = 16)

Per predictor, the threshold with the best one-to-many component F1 on the synthetic validation tasks (n = 16, ellipse supports and ellipse references, components > 250 px, task mean; ties go to 0.75). No ICU information is used; arm A is calibrated on its own validation families. Primary metric: the table above.

| predictor | chosen threshold | val F1 at chosen | val F1 at primary | ICU one-to-many at chosen (95% CI) | ICU at primary | vs arm A at chosen (95% CI) |
|---|---|---|---|---|---|---|
| dcama_continuous | 0.3 | 0.598 | 0.536 | 0.391 (0.359-0.423) | 0.363 | -0.090 (-0.143 to -0.037) |
| dcama_mixed | 0.3 | 0.559 | 0.534 | 0.378 (0.343-0.414) | 0.339 | -0.104 (-0.156 to -0.049) |
| fsdiff_mixed | 0.3 | 0.514 | 0.470 | 0.355 (0.321-0.390) | 0.343 | -0.127 (-0.182 to -0.067) |
| fsdiff_mixed_n0 | 0.4 | 0.365 | 0.269 | 0.194 (0.141-0.250) | 0.176 | - |
| none_boolean | 0.3 | 0.352 | 0.255 | 0.204 (0.160-0.254) | 0.174 | - |
| arm_a_supervised | 0.3 | 0.652 | 0.600 | 0.482 (0.430-0.536) | 0.506 | - |

## Synthetic validation (selection manifest, n = 16, first draw, 4 queries per task)

Mean signed Dice of the shown queries (|p| > 0.5 vs GT > 0.001); arm A was trained on these families.

| task | arm_a_supervised | dcama_continuous | dcama_mixed | fsdiff_mixed | none_boolean |
|---|---|---|---|---|---|
| [consolidation|appearance](val/consolidation_appearance.png) | 0.37 | 0.55 | 0.61 | 0.50 | 0.23 |
| [consolidation|disappearance](val/consolidation_disappearance.png) | 0.49 | 0.63 | 0.54 | 0.36 | 0.15 |
| [fluid_overload|appearance](val/fluid_overload_appearance.png) | 0.43 | 0.46 | 0.47 | 0.45 | 0.10 |
| [fluid_overload|disappearance](val/fluid_overload_disappearance.png) | 0.90 | 0.85 | 0.85 | 0.75 | 0.26 |
| [pleural_effusion|appearance](val/pleural_effusion_appearance.png) | 0.37 | 0.24 | 0.33 | 0.35 | 0.00 |
| [pleural_effusion|disappearance](val/pleural_effusion_disappearance.png) | 0.88 | 0.51 | 0.48 | 0.21 | 0.04 |
| [pneumothorax|appearance](val/pneumothorax_appearance.png) | 0.62 | 0.31 | 0.38 | 0.45 | 0.00 |
| [pneumothorax|disappearance](val/pneumothorax_disappearance.png) | 0.82 | 0.42 | 0.36 | 0.21 | 0.04 |

## ICU pairs (maps at n = 16; per-pair one-to-many F1, mean of readers)

| pair | consensus components | arm_a_supervised | dcama_continuous | dcama_mixed | fsdiff_mixed | none_boolean |
|---|---|---|---|---|---|---|
| [pair1](icu/pair1.png) | 5 | 0.00 | 0.13 | 0.18 | 0.13 | 0.13 |
| [pair2](icu/pair2.png) | 4 | 0.65 | 0.28 | 0.35 | 0.66 | 0.00 |
| [pair3](icu/pair3.png) | 5 | 0.77 | 0.06 | 0.07 | 0.00 | 0.00 |
| [pair4](icu/pair4.png) | 7 | 0.28 | 0.18 | 0.54 | 0.16 | 0.00 |
| [pair5](icu/pair5.png) | 4 | 0.58 | 0.18 | 0.18 | 0.18 | 0.00 |
| [pair6](icu/pair6.png) | 3 | 0.13 | 0.20 | 0.00 | 0.67 | 0.00 |
| [pair7](icu/pair7.png) | 5 | 0.44 | 0.57 | 0.47 | 0.00 | 0.00 |
| [pair8](icu/pair8.png) | 4 | 0.87 | 0.93 | 0.93 | 0.93 | 0.52 |
| [pair9](icu/pair9.png) | 3 | 0.92 | 0.46 | 0.84 | 0.38 | 0.00 |
| [pair10](icu/pair10.png) | 4 | 0.00 | 0.43 | 0.46 | 0.53 | 0.00 |
| [pair11](icu/pair11.png) | 2 | 0.80 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair12](icu/pair12.png) | 5 | 0.40 | 0.16 | 0.16 | 0.13 | 0.20 |
| [pair13](icu/pair13.png) | 5 | 0.93 | 0.87 | 0.77 | 0.43 | 0.00 |
| [pair14](icu/pair14.png) | 3 | 0.13 | 0.13 | 0.27 | 0.00 | 0.20 |
| [pair15](icu/pair15.png) | 2 | 1.00 | 1.00 | 0.81 | 0.75 | 0.53 |
| [pair16](icu/pair16.png) | 4 | 0.58 | 0.33 | 0.13 | 0.00 | 0.20 |
| [pair17](icu/pair17.png) | 4 | 0.47 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair18](icu/pair18.png) | 5 | 0.15 | 0.31 | 0.15 | 0.43 | 0.28 |
| [pair19](icu/pair19.png) | 3 | 0.21 | 0.38 | 0.45 | 0.45 | 0.63 |
| [pair20](icu/pair20.png) | 2 | 0.75 | 0.31 | 0.48 | 0.31 | 0.00 |
| [pair21](icu/pair21.png) | 4 | 0.61 | 0.00 | 0.00 | 0.29 | 0.00 |
| [pair22](icu/pair22.png) | 4 | 0.56 | 0.51 | 0.54 | 0.52 | 0.00 |
| [pair23](icu/pair23.png) | 3 | 0.45 | 0.31 | 0.18 | 0.18 | 0.00 |
| [pair24](icu/pair24.png) | 1 | 0.00 | 0.55 | 0.55 | 0.42 | 0.37 |
| [pair25](icu/pair25.png) | 5 | 0.45 | 0.10 | 0.30 | 0.00 | 0.00 |
| [pair26](icu/pair26.png) | 2 | 0.63 | 0.32 | 0.32 | 0.48 | 0.00 |
| [pair27](icu/pair27.png) | 3 | 0.80 | 0.10 | 0.52 | 0.20 | 0.00 |
| [pair28](icu/pair28.png) | 2 | 1.00 | 0.63 | 0.80 | 1.00 | 0.67 |
| [pair29](icu/pair29.png) | 3 | 0.29 | 0.85 | 0.47 | 0.85 | 0.72 |
| [pair30](icu/pair30.png) | 2 | 0.00 | 0.57 | 0.20 | 0.25 | 0.00 |
| [pair31](icu/pair31.png) | 3 | 0.43 | 0.07 | 0.43 | 0.00 | 0.00 |
| [pair32](icu/pair32.png) | 3 | 0.49 | 0.10 | 0.10 | 0.49 | 0.16 |
| [pair33](icu/pair33.png) | 2 | 0.52 | 0.00 | 0.00 | 0.50 | 0.53 |
| [pair34](icu/pair34.png) | 3 | 0.00 | 0.53 | 0.12 | 0.00 | 0.63 |
| [pair35](icu/pair35.png) | 4 | 0.20 | 0.00 | 0.13 | 0.13 | 0.20 |
| [pair36](icu/pair36.png) | 3 | 0.54 | 0.00 | 0.00 | 0.43 | 0.00 |
| [pair37](icu/pair37.png) | 6 | 0.08 | 0.20 | 0.23 | 0.20 | 0.00 |
| [pair38](icu/pair38.png) | 4 | 0.21 | 0.30 | 0.21 | 0.47 | 0.30 |
| [pair39](icu/pair39.png) | 4 | 0.72 | 0.68 | 0.58 | 0.68 | 0.28 |
| [pair40](icu/pair40.png) | 2 | 0.00 | 0.00 | 0.23 | 0.53 | 0.00 |
| [pair41](icu/pair41.png) | 3 | 0.00 | 0.58 | 0.18 | 0.18 | 0.10 |
| [pair42](icu/pair42.png) | 1 | 0.00 | 0.55 | 0.34 | 0.37 | 0.20 |
| [pair43](icu/pair43.png) | 3 | 0.50 | 0.45 | 0.52 | 0.45 | 0.00 |
| [pair44](icu/pair44.png) | 2 | 0.00 | 0.48 | 0.48 | 0.93 | 0.63 |
| [pair45](icu/pair45.png) | 2 | 1.00 | 0.57 | 0.00 | 0.00 | 0.00 |
| [pair46](icu/pair46.png) | 4 | 0.20 | 0.00 | 0.00 | 0.10 | 0.20 |
| [pair47](icu/pair47.png) | 3 | 0.67 | 0.10 | 0.13 | 0.00 | 0.00 |
| [pair48](icu/pair48.png) | 3 | 0.23 | 0.00 | 0.00 | 0.27 | 0.00 |
| [pair49](icu/pair49.png) | 3 | 0.33 | 0.29 | 0.43 | 0.15 | 0.00 |
| [pair50](icu/pair50.png) | 5 | 0.40 | 0.10 | 0.21 | 0.10 | 0.00 |
| [pair51](icu/pair51.png) | 2 | 0.93 | 0.93 | 0.93 | 0.20 | 0.00 |
| [pair52](icu/pair52.png) | 2 | 0.51 | 0.80 | 0.27 | 0.27 | 0.00 |
| [pair53](icu/pair53.png) | 2 | 0.67 | 0.62 | 0.62 | 0.57 | 0.48 |
| [pair54](icu/pair54.png) | 2 | 0.40 | 0.00 | 0.00 | 0.00 | 0.20 |
| [pair55](icu/pair55.png) | 3 | 0.47 | 0.40 | 0.10 | 0.47 | 0.40 |
| [pair56](icu/pair56.png) | 1 | 0.00 | 0.50 | 0.00 | 1.00 | 0.00 |
| [pair57](icu/pair57.png) | 4 | 0.13 | 0.23 | 0.13 | 0.20 | 0.00 |
| [pair58](icu/pair58.png) | 2 | 0.43 | 0.43 | 0.41 | 0.47 | 0.43 |
| [pair59](icu/pair59.png) | 4 | 0.40 | 0.00 | 0.16 | 0.00 | 0.00 |
| [pair60](icu/pair60.png) | 3 | 0.10 | 0.07 | 0.07 | 0.40 | 0.00 |
| [pair61](icu/pair61.png) | 6 | 0.00 | 0.10 | 0.13 | 0.10 | 0.13 |
| [pair62](icu/pair62.png) | 2 | 0.93 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair63](icu/pair63.png) | 4 | 0.70 | 0.43 | 0.33 | 0.43 | 0.21 |
| [pair64](icu/pair64.png) | 2 | 0.93 | 0.83 | 0.65 | 0.53 | 0.00 |
| [pair65](icu/pair65.png) | 4 | 0.20 | 0.16 | 0.08 | 0.20 | 0.13 |
| [pair66](icu/pair66.png) | 4 | 0.00 | 0.00 | 0.00 | 0.27 | 0.00 |
| [pair67](icu/pair67.png) | 3 | 0.40 | 0.47 | 0.33 | 0.33 | 0.00 |
| [pair68](icu/pair68.png) | 4 | 0.20 | 0.20 | 0.16 | 0.21 | 0.20 |
| [pair69](icu/pair69.png) | 1 | 0.65 | 0.41 | 0.65 | 0.50 | 0.60 |
| [pair70](icu/pair70.png) | 3 | 0.00 | 0.00 | 0.08 | 0.53 | 0.26 |
| [pair71](icu/pair71.png) | 4 | 0.00 | 0.46 | 0.37 | 0.69 | 0.00 |
| [pair72](icu/pair72.png) | 3 | 0.43 | 0.00 | 0.13 | 0.08 | 0.00 |
| [pair73](icu/pair73.png) | 3 | 0.53 | 0.13 | 0.25 | 0.00 | 0.20 |
| [pair74](icu/pair74.png) | 3 | 0.70 | 0.43 | 0.43 | 0.70 | 0.00 |
| [pair75](icu/pair75.png) | 3 | 0.63 | 0.31 | 0.15 | 0.00 | 0.20 |
| [pair76](icu/pair76.png) | 6 | 0.31 | 0.00 | 0.00 | 0.44 | 0.00 |
| [pair77](icu/pair77.png) | 3 | 0.00 | 0.27 | 0.37 | 0.37 | 0.00 |
| [pair78](icu/pair78.png) | 5 | 0.20 | 0.30 | 0.33 | 0.25 | 0.00 |
| [pair79](icu/pair79.png) | 3 | 0.33 | 0.27 | 0.30 | 0.36 | 0.10 |
| [pair80](icu/pair80.png) | 1 | 0.53 | 0.40 | 0.00 | 0.40 | 0.00 |
| [pair81](icu/pair81.png) | 3 | 0.72 | 0.50 | 0.40 | 0.13 | 0.00 |
| [pair82](icu/pair82.png) | 5 | 0.30 | 0.20 | 0.24 | 0.20 | 0.30 |
| [pair83](icu/pair83.png) | 1 | 1.00 | 0.00 | 0.87 | 0.00 | 0.13 |
| [pair84](icu/pair84.png) | 4 | 0.63 | 0.88 | 0.83 | 0.83 | 0.45 |
| [pair85](icu/pair85.png) | 3 | 0.77 | 0.00 | 0.00 | 0.00 | 0.00 |
| [pair86](icu/pair86.png) | 2 | 0.60 | 0.23 | 0.08 | 0.18 | 0.00 |
| [pair87](icu/pair87.png) | 3 | 0.00 | 0.48 | 0.57 | 0.20 | 0.00 |
| [pair88](icu/pair88.png) | 4 | 0.80 | 0.57 | 0.57 | 0.60 | 0.67 |
| [pair89](icu/pair89.png) | 2 | 0.00 | 0.20 | 0.00 | 0.27 | 0.00 |
| [pair90](icu/pair90.png) | 3 | 0.47 | 0.00 | 0.20 | 0.10 | 0.20 |
| [pair91](icu/pair91.png) | 3 | 0.96 | 0.96 | 0.92 | 0.46 | 0.00 |
| [pair92](icu/pair92.png) | 5 | 0.54 | 0.14 | 0.13 | 0.06 | 0.00 |
| [pair93](icu/pair93.png) | 2 | 0.74 | 0.93 | 0.57 | 0.13 | 0.80 |
| [pair94](icu/pair94.png) | 3 | 0.00 | 0.00 | 0.00 | 0.54 | 0.00 |
| [pair95](icu/pair95.png) | 3 | 0.93 | 0.07 | 0.07 | 0.00 | 0.00 |
| [pair96](icu/pair96.png) | 2 | 1.00 | 0.73 | 1.00 | 0.80 | 0.80 |
| [pair97](icu/pair97.png) | 3 | 0.53 | 0.00 | 0.00 | 0.08 | 0.00 |
| [pair98](icu/pair98.png) | 5 | 0.63 | 0.10 | 0.12 | 0.10 | 0.08 |
| [pair99](icu/pair99.png) | 3 | 0.12 | 0.08 | 0.12 | 0.08 | 0.00 |
| [pair100](icu/pair100.png) | 2 | 0.87 | 0.28 | 0.28 | 0.37 | 0.28 |
