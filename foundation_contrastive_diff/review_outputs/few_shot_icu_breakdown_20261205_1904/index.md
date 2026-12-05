# ICU-100 breakdown: thresholds, and why the runs differ

Supports: clinicians' marks of >= 1 of 5 from the other query groups, n = 16, mean map of 5 draws (the maps of the review panels). F1 = the review's one-to-many F1: region counts pooled over the 100 pairs, mean of the five clinicians, components > 250 px. 'Marks' = union of all clinicians' marks of the pair (mean 0.156 of the image).

Heads: r2_fsdiff = fsdiff of run_few_shot_6_9_12 (epoch 22); r2_memory = memory of run_few_shot_6_9_12 (epoch 16); r2_dcama = dcama of run_few_shot_6_9_12 (epoch 12); r7_fsdiff = fsdiff of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7_memory = memory of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7_dcama = dcama of run_few_shot_6_9_12_run7_wide_empty (epoch 14)

## F1 by fixed threshold of |score|

0.75 was tuned for arm A. 'Mean' = mean F1 over the thresholds (a threshold-free summary).

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 | best | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r2_fsdiff | 0.443 | 0.437 | 0.435 | 0.439 | 0.431 | 0.440 | 0.428 | 0.410 | 0.392 | 0.443 @0.05 | 0.428 |
| r2_fsdiff_n0 | 0.340 | 0.324 | 0.316 | 0.315 | 0.308 | 0.304 | 0.294 | 0.290 | 0.244 | 0.340 @0.05 | 0.304 |
| r2_memory | 0.388 | 0.396 | 0.424 | 0.434 | 0.435 | 0.442 | 0.444 | 0.419 | 0.319 | 0.444 @0.6 | 0.411 |
| r2_dcama | 0.395 | 0.412 | 0.406 | 0.410 | 0.414 | 0.398 | 0.400 | 0.385 | 0.324 | 0.414 @0.4 | 0.394 |
| r7_fsdiff | 0.485 | 0.490 | 0.484 | 0.494 | 0.502 | 0.479 | 0.469 | 0.438 | 0.347 | 0.502 @0.4 | 0.465 |
| r7_fsdiff_n0 | 0.369 | 0.359 | 0.318 | 0.308 | 0.301 | 0.283 | 0.287 | 0.266 | 0.192 | 0.369 @0.05 | 0.298 |
| r7_memory | 0.490 | 0.498 | 0.486 | 0.475 | 0.446 | 0.446 | 0.437 | 0.413 | 0.286 | 0.498 @0.1 | 0.442 |
| r7_dcama | 0.521 | 0.477 | 0.490 | 0.465 | 0.465 | 0.455 | 0.439 | 0.403 | 0.297 | 0.521 @0.05 | 0.446 |
| arm_a_supervised | 0.460 | 0.449 | 0.471 | 0.480 | 0.497 | 0.488 | 0.519 | 0.505 | 0.477 | 0.519 @0.6 | 0.483 |

## F1 by threshold relative to each map's own peak

Each map is divided by its own maximum |score| before thresholding, so a head (or an image) with weaker scores is not penalised for it. Mean peak |score| per predictor in the last column.

| predictor | x0.1 | x0.2 | x0.3 | x0.4 | x0.5 | x0.6 | x0.7 | x0.8 | x0.9 | mean peak |
|---|---|---|---|---|---|---|---|---|---|---|
| r2_fsdiff | 0.442 | 0.437 | 0.438 | 0.425 | 0.435 | 0.429 | 0.417 | 0.411 | 0.400 | 0.958 |
| r2_fsdiff_n0 | 0.325 | 0.313 | 0.315 | 0.309 | 0.307 | 0.297 | 0.292 | 0.296 | 0.257 | 0.906 |
| r2_memory | 0.396 | 0.421 | 0.432 | 0.434 | 0.448 | 0.448 | 0.432 | 0.418 | 0.381 | 0.940 |
| r2_dcama | 0.416 | 0.407 | 0.409 | 0.411 | 0.402 | 0.394 | 0.394 | 0.380 | 0.374 | 0.925 |
| r7_fsdiff | 0.493 | 0.479 | 0.487 | 0.488 | 0.483 | 0.477 | 0.473 | 0.457 | 0.425 | 0.890 |
| r7_fsdiff_n0 | 0.370 | 0.346 | 0.323 | 0.324 | 0.303 | 0.296 | 0.286 | 0.282 | 0.270 | 0.817 |
| r7_memory | 0.494 | 0.485 | 0.470 | 0.459 | 0.452 | 0.454 | 0.438 | 0.406 | 0.390 | 0.893 |
| r7_dcama | 0.508 | 0.493 | 0.483 | 0.463 | 0.457 | 0.449 | 0.445 | 0.410 | 0.375 | 0.878 |
| arm_a_supervised | 0.454 | 0.454 | 0.454 | 0.467 | 0.468 | 0.499 | 0.499 | 0.498 | 0.489 | 0.837 |

## Threshold chosen on ICU, cross-validated over the 10 query groups

Per predictor and variant, the threshold with the best F1 on 9 groups is applied to the 10th; the cross-validated F1 pools the held-out groups, and the bootstrap (pairs) repeats the choice. Best on all pairs = picking the best column above (optimistic). 'vs arm A': paired difference with arm A choosing its own threshold the same way.

| predictor | variant | cross-validated F1 (95% CI) | best on all pairs | chosen in the folds | vs arm A (95% CI) |
|---|---|---|---|---|---|
| r2_fsdiff | fixed | 0.438 (0.395-0.474) | 0.05 0.443 | 0.05 x9, 0.5 x1 | -0.081 (-0.139 to -0.004) |
| r2_fsdiff | peak-relative | 0.437 (0.392-0.477) | peak x0.1 0.442 | peak x0.1 x9, peak x0.3 x1 | -0.045 (-0.124 to +0.029) |
| r2_fsdiff | either | 0.430 (0.395-0.476) | 0.05 0.443 | 0.05 x6, peak x0.1 x3, 0.5 x1 | -0.089 (-0.140 to +0.002) |
| r2_fsdiff_n0 | fixed | 0.340 (0.295-0.375) | 0.05 0.340 | 0.05 x10 | -0.179 (-0.239 to -0.111) |
| r2_fsdiff_n0 | peak-relative | 0.325 (0.276-0.363) | peak x0.1 0.325 | peak x0.1 x10 | -0.157 (-0.235 to -0.088) |
| r2_fsdiff_n0 | either | 0.340 (0.292-0.375) | 0.05 0.340 | 0.05 x10 | -0.179 (-0.237 to -0.109) |
| r2_memory | fixed | 0.435 (0.387-0.487) | 0.6 0.444 | 0.6 x8, 0.5 x2 | -0.084 (-0.137 to -0.003) |
| r2_memory | peak-relative | 0.441 (0.394-0.492) | peak x0.5 0.448 | peak x0.5 x6, peak x0.6 x4 | -0.041 (-0.109 to +0.033) |
| r2_memory | either | 0.441 (0.393-0.488) | peak x0.5 0.448 | peak x0.5 x6, peak x0.6 x4 | -0.078 (-0.130 to +0.005) |
| r2_dcama | fixed | 0.393 (0.361-0.451) | 0.4 0.414 | 0.4 x5, 0.1 x4, 0.3 x1 | -0.126 (-0.175 to -0.030) |
| r2_dcama | peak-relative | 0.409 (0.357-0.443) | peak x0.1 0.416 | peak x0.1 x9, peak x0.3 x1 | -0.073 (-0.157 to -0.005) |
| r2_dcama | either | 0.396 (0.358-0.448) | peak x0.1 0.416 | peak x0.1 x6, 0.4 x3, 0.3 x1 | -0.123 (-0.177 to -0.032) |
| r7_fsdiff | fixed | 0.493 (0.427-0.547) | 0.4 0.502 | 0.4 x9, 0.3 x1 | -0.026 (-0.098 to +0.054) |
| r7_fsdiff | peak-relative | 0.469 (0.423-0.528) | peak x0.1 0.493 | peak x0.1 x7, peak x0.4 x2, peak x0.5 x1 | -0.013 (-0.088 to +0.069) |
| r7_fsdiff | either | 0.476 (0.426-0.544) | 0.4 0.502 | 0.4 x8, peak x0.1 x2 | -0.043 (-0.100 to +0.059) |
| r7_fsdiff_n0 | fixed | 0.369 (0.317-0.415) | 0.05 0.369 | 0.05 x10 | -0.150 (-0.211 to -0.070) |
| r7_fsdiff_n0 | peak-relative | 0.370 (0.321-0.419) | peak x0.1 0.370 | peak x0.1 x10 | -0.112 (-0.186 to -0.042) |
| r7_fsdiff_n0 | either | 0.360 (0.319-0.418) | peak x0.1 0.370 | 0.05 x6, peak x0.1 x4 | -0.159 (-0.207 to -0.068) |
| r7_memory | fixed | 0.488 (0.440-0.537) | 0.1 0.498 | 0.1 x9, 0.05 x1 | -0.031 (-0.084 to +0.052) |
| r7_memory | peak-relative | 0.494 (0.444-0.537) | peak x0.1 0.494 | peak x0.1 x10 | +0.013 (-0.057 to +0.076) |
| r7_memory | either | 0.488 (0.438-0.538) | 0.1 0.498 | 0.1 x9, 0.05 x1 | -0.031 (-0.086 to +0.054) |
| r7_dcama | fixed | 0.521 (0.478-0.558) | 0.05 0.521 | 0.05 x10 | +0.002 (-0.057 to +0.076) |
| r7_dcama | peak-relative | 0.508 (0.457-0.551) | peak x0.1 0.508 | peak x0.1 x10 | +0.026 (-0.052 to +0.098) |
| r7_dcama | either | 0.521 (0.468-0.557) | 0.05 0.521 | 0.05 x10 | +0.002 (-0.058 to +0.078) |
| arm_a_supervised | fixed | 0.519 (0.445-0.573) | 0.6 0.519 | 0.6 x10 | - |
| arm_a_supervised | peak-relative | 0.482 (0.408-0.549) | peak x0.6 0.499 | peak x0.6 x5, peak x0.7 x4, peak x0.8 x1 | - |
| arm_a_supervised | either | 0.519 (0.440-0.572) | 0.6 0.519 | 0.6 x10 | - |

![F1 by threshold](thresholds.png)

## Scored area by fixed threshold

Mean fraction of the image in scored regions (|score| above the threshold, components > 250 px).

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| r2_fsdiff | 0.230 | 0.191 | 0.154 | 0.134 | 0.119 | 0.105 | 0.093 | 0.071 | 0.034 |
| r2_fsdiff_n0 | 0.071 | 0.057 | 0.046 | 0.041 | 0.038 | 0.034 | 0.031 | 0.026 | 0.013 |
| r2_memory | 0.308 | 0.250 | 0.195 | 0.163 | 0.139 | 0.119 | 0.099 | 0.066 | 0.023 |
| r2_dcama | 0.217 | 0.172 | 0.132 | 0.109 | 0.092 | 0.077 | 0.064 | 0.042 | 0.014 |
| r7_fsdiff | 0.246 | 0.196 | 0.150 | 0.124 | 0.105 | 0.089 | 0.074 | 0.048 | 0.019 |
| r7_fsdiff_n0 | 0.049 | 0.035 | 0.026 | 0.022 | 0.019 | 0.017 | 0.015 | 0.010 | 0.004 |
| r7_memory | 0.243 | 0.191 | 0.144 | 0.117 | 0.098 | 0.081 | 0.065 | 0.043 | 0.017 |
| r7_dcama | 0.286 | 0.230 | 0.175 | 0.141 | 0.116 | 0.095 | 0.076 | 0.051 | 0.019 |
| arm_a_supervised | 0.235 | 0.208 | 0.180 | 0.163 | 0.149 | 0.137 | 0.125 | 0.107 | 0.082 |

## Confidence, sign and location (fixed threshold 0.75)

Inside = pixels any clinician marked; sign agreement = predicted pixels (> 0.5) inside single-sign marks with the clinicians' sign; in marks = scored pixels (> 0.75) inside any mark; F1 per sign pools the regions over the pairs.

| predictor | mean abs score inside / outside | inside > 0.5 / > 0.75 | outside > 0.5 / > 0.75 | sign agreement | scored in marks | F1 positive / negative findings | regions / pair (+ / - total) |
|---|---|---|---|---|---|---|---|
| r2_fsdiff | 0.374 / 0.065 | 0.370 / 0.267 | 0.057 / 0.036 | 0.765 | 0.569 | 0.439 / 0.376 | 2.63 (140 / 123) |
| r2_fsdiff_n0 | 0.138 / 0.020 | 0.135 / 0.107 | 0.018 / 0.013 | 0.766 | 0.574 | 0.295 / 0.284 | 1.80 (94 / 86) |
| r2_memory | 0.401 / 0.086 | 0.404 / 0.240 | 0.068 / 0.035 | 0.789 | 0.545 | 0.429 / 0.404 | 2.47 (146 / 101) |
| r2_dcama | 0.323 / 0.048 | 0.315 / 0.189 | 0.034 / 0.016 | 0.776 | 0.679 | 0.394 / 0.370 | 2.04 (136 / 68) |
| r7_fsdiff | 0.359 / 0.053 | 0.352 / 0.213 | 0.039 / 0.016 | 0.830 | 0.717 | 0.463 / 0.410 | 1.32 (67 / 65) |
| r7_fsdiff_n0 | 0.086 / 0.010 | 0.074 / 0.049 | 0.007 / 0.004 | 0.940 | 0.691 | 0.322 / 0.161 | 0.92 (74 / 18) |
| r7_memory | 0.312 / 0.056 | 0.296 / 0.171 | 0.039 / 0.018 | 0.846 | 0.641 | 0.438 / 0.374 | 1.25 (85 / 40) |
| r7_dcama | 0.342 / 0.071 | 0.323 / 0.187 | 0.051 / 0.023 | 0.868 | 0.614 | 0.414 / 0.385 | 1.11 (77 / 34) |
| arm_a_supervised | 0.395 / 0.093 | 0.393 / 0.318 | 0.086 / 0.065 | 0.889 | 0.495 | 0.526 / 0.476 | 1.50 (85 / 65) |

![confidence](confidence.png)

## Pairs where r2_fsdiff (@0.05) and r7_fsdiff (@0.4) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | r2_fsdiff | r7_fsdiff | difference |
|---|---|---|---|
| pair3 | 0.61 | 0.10 | +0.51 |
| pair47 | 0.54 | 0.13 | +0.41 |
| pair62 | 0.39 | 0.00 | +0.39 |
| pair17 | 0.51 | 0.14 | +0.37 |
| pair11 | 0.70 | 0.35 | +0.35 |
| pair22 | 0.63 | 0.34 | +0.29 |
| pair98 | 0.40 | 0.12 | +0.28 |
| pair100 | 0.59 | 0.32 | +0.27 |
| pair30 | 0.52 | 0.27 | +0.25 |
| pair89 | 0.44 | 0.20 | +0.24 |
| pair8 | 0.52 | 0.93 | -0.41 |
| pair52 | 0.37 | 0.80 | -0.43 |
| pair94 | 0.16 | 0.60 | -0.44 |
| pair83 | 0.56 | 1.00 | -0.44 |
| pair53 | 0.39 | 0.85 | -0.46 |
| pair26 | 0.39 | 0.93 | -0.55 |
| pair28 | 0.44 | 1.00 | -0.56 |
| pair81 | 0.34 | 0.90 | -0.56 |
| pair56 | 0.33 | 1.00 | -0.67 |
| pair23 | 0.00 | 0.69 | -0.69 |

## Pairs where r2_memory (@0.6) and r7_memory (@0.1) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | r2_memory | r7_memory | difference |
|---|---|---|---|
| pair85 | 0.87 | 0.52 | +0.35 |
| pair11 | 0.70 | 0.38 | +0.32 |
| pair70 | 0.85 | 0.54 | +0.32 |
| pair71 | 0.85 | 0.54 | +0.31 |
| pair43 | 0.52 | 0.27 | +0.24 |
| pair9 | 0.81 | 0.63 | +0.18 |
| pair3 | 0.43 | 0.25 | +0.18 |
| pair29 | 0.82 | 0.69 | +0.13 |
| pair49 | 0.49 | 0.37 | +0.11 |
| pair20 | 0.62 | 0.51 | +0.11 |
| pair31 | 0.51 | 0.79 | -0.27 |
| pair53 | 0.67 | 0.95 | -0.28 |
| pair44 | 0.19 | 0.48 | -0.29 |
| pair52 | 0.51 | 0.80 | -0.29 |
| pair41 | 0.18 | 0.49 | -0.31 |
| pair23 | 0.00 | 0.41 | -0.41 |
| pair67 | 0.44 | 0.87 | -0.43 |
| pair100 | 0.28 | 0.73 | -0.45 |
| pair64 | 0.40 | 0.93 | -0.53 |
| pair77 | 0.00 | 0.60 | -0.60 |

## Pairs where r2_dcama (@0.4) and r7_dcama (@0.05) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | r2_dcama | r7_dcama | difference |
|---|---|---|---|
| pair83 | 1.00 | 0.46 | +0.54 |
| pair14 | 0.40 | 0.16 | +0.24 |
| pair13 | 0.93 | 0.70 | +0.23 |
| pair72 | 0.63 | 0.39 | +0.23 |
| pair20 | 0.93 | 0.71 | +0.22 |
| pair29 | 0.82 | 0.61 | +0.21 |
| pair4 | 0.82 | 0.61 | +0.20 |
| pair82 | 0.39 | 0.20 | +0.19 |
| pair40 | 0.55 | 0.38 | +0.17 |
| pair56 | 0.67 | 0.50 | +0.17 |
| pair23 | 0.15 | 0.54 | -0.39 |
| pair99 | 0.10 | 0.50 | -0.40 |
| pair67 | 0.44 | 0.87 | -0.43 |
| pair100 | 0.28 | 0.73 | -0.45 |
| pair26 | 0.48 | 0.93 | -0.45 |
| pair53 | 0.54 | 1.00 | -0.46 |
| pair63 | 0.43 | 0.95 | -0.52 |
| pair70 | 0.34 | 0.93 | -0.59 |
| pair54 | 0.00 | 0.60 | -0.60 |
| pair44 | 0.00 | 0.63 | -0.63 |
