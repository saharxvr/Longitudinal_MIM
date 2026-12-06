# ICU-100 breakdown: thresholds, and why the runs differ

Supports: clinicians' marks of >= 1 of 5 from the other query groups (groups of patients: a patient's pairs never support each other), n = 16, mean map of 5 draws (the maps of the review panels). F1 = the review's one-to-many F1: region counts pooled over the 100 pairs, mean of the five clinicians, components > 250 px. 'Marks' = union of all clinicians' marks of the pair (mean 0.156 of the image).

Heads: r2_fsdiff = fsdiff of run_few_shot_6_9_12 (epoch 22); r2_memory = memory of run_few_shot_6_9_12 (epoch 16); r2_dcama = dcama of run_few_shot_6_9_12 (epoch 12); r7_fsdiff = fsdiff of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7_memory = memory of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7_dcama = dcama of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7n_fsdiff = fsdiff of run_few_shot_6_9_12_run7_no_t2near (epoch 17); r7n_memory = memory of run_few_shot_6_9_12_run7_no_t2near (epoch 16); r7n_dcama = dcama of run_few_shot_6_9_12_run7_no_t2near (epoch 11)

## F1 by fixed threshold of |score|

0.75 was tuned for arm A. 'Mean' = mean F1 over the thresholds (a threshold-free summary).

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 | best | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r2_fsdiff | 0.448 | 0.437 | 0.444 | 0.434 | 0.436 | 0.426 | 0.427 | 0.399 | 0.380 | 0.448 @0.05 | 0.426 |
| r2_fsdiff_n0 | 0.338 | 0.322 | 0.315 | 0.314 | 0.308 | 0.305 | 0.295 | 0.290 | 0.244 | 0.338 @0.05 | 0.304 |
| r2_memory | 0.384 | 0.403 | 0.413 | 0.426 | 0.441 | 0.437 | 0.451 | 0.415 | 0.319 | 0.451 @0.6 | 0.410 |
| r2_dcama | 0.394 | 0.413 | 0.415 | 0.411 | 0.398 | 0.402 | 0.402 | 0.381 | 0.304 | 0.415 @0.2 | 0.391 |
| r7_fsdiff | 0.482 | 0.494 | 0.485 | 0.495 | 0.493 | 0.484 | 0.480 | 0.448 | 0.360 | 0.495 @0.3 | 0.469 |
| r7_fsdiff_n0 | 0.369 | 0.358 | 0.317 | 0.307 | 0.301 | 0.283 | 0.286 | 0.266 | 0.192 | 0.369 @0.05 | 0.298 |
| r7_memory | 0.478 | 0.490 | 0.499 | 0.485 | 0.471 | 0.459 | 0.450 | 0.402 | 0.298 | 0.499 @0.2 | 0.448 |
| r7_dcama | 0.518 | 0.507 | 0.499 | 0.477 | 0.478 | 0.455 | 0.428 | 0.399 | 0.292 | 0.518 @0.05 | 0.450 |
| r7n_fsdiff | 0.465 | 0.461 | 0.465 | 0.466 | 0.463 | 0.466 | 0.440 | 0.432 | 0.318 | 0.466 @0.3 | 0.442 |
| r7n_fsdiff_n0 | 0.424 | 0.406 | 0.389 | 0.366 | 0.360 | 0.354 | 0.339 | 0.275 | 0.202 | 0.424 @0.05 | 0.346 |
| r7n_memory | 0.453 | 0.478 | 0.454 | 0.425 | 0.400 | 0.373 | 0.357 | 0.318 | 0.210 | 0.478 @0.1 | 0.385 |
| r7n_dcama | 0.468 | 0.468 | 0.445 | 0.429 | 0.429 | 0.398 | 0.377 | 0.370 | 0.241 | 0.468 @0.1 | 0.403 |
| arm_a_supervised | 0.460 | 0.443 | 0.469 | 0.482 | 0.495 | 0.488 | 0.521 | 0.503 | 0.477 | 0.521 @0.6 | 0.482 |

## F1 by threshold relative to each map's own peak

Each map is divided by its own maximum |score| before thresholding, so a head (or an image) with weaker scores is not penalised for it. Mean peak |score| per predictor in the last column.

| predictor | x0.1 | x0.2 | x0.3 | x0.4 | x0.5 | x0.6 | x0.7 | x0.8 | x0.9 | mean peak |
|---|---|---|---|---|---|---|---|---|---|---|
| r2_fsdiff | 0.435 | 0.445 | 0.434 | 0.433 | 0.429 | 0.427 | 0.430 | 0.405 | 0.381 | 0.962 |
| r2_fsdiff_n0 | 0.326 | 0.312 | 0.315 | 0.309 | 0.307 | 0.297 | 0.291 | 0.296 | 0.257 | 0.906 |
| r2_memory | 0.399 | 0.414 | 0.429 | 0.436 | 0.437 | 0.446 | 0.441 | 0.429 | 0.389 | 0.939 |
| r2_dcama | 0.412 | 0.420 | 0.412 | 0.415 | 0.405 | 0.402 | 0.404 | 0.386 | 0.372 | 0.926 |
| r7_fsdiff | 0.491 | 0.483 | 0.491 | 0.493 | 0.488 | 0.488 | 0.477 | 0.462 | 0.439 | 0.896 |
| r7_fsdiff_n0 | 0.371 | 0.345 | 0.322 | 0.322 | 0.304 | 0.296 | 0.286 | 0.282 | 0.270 | 0.817 |
| r7_memory | 0.492 | 0.489 | 0.490 | 0.470 | 0.464 | 0.458 | 0.451 | 0.416 | 0.386 | 0.890 |
| r7_dcama | 0.513 | 0.496 | 0.501 | 0.483 | 0.472 | 0.449 | 0.436 | 0.416 | 0.360 | 0.879 |
| r7n_fsdiff | 0.466 | 0.460 | 0.471 | 0.455 | 0.462 | 0.462 | 0.451 | 0.421 | 0.399 | 0.872 |
| r7n_fsdiff_n0 | 0.411 | 0.403 | 0.378 | 0.371 | 0.363 | 0.354 | 0.347 | 0.333 | 0.287 | 0.807 |
| r7n_memory | 0.453 | 0.459 | 0.450 | 0.430 | 0.407 | 0.377 | 0.364 | 0.345 | 0.314 | 0.782 |
| r7n_dcama | 0.461 | 0.451 | 0.440 | 0.426 | 0.416 | 0.397 | 0.390 | 0.379 | 0.363 | 0.884 |
| arm_a_supervised | 0.452 | 0.453 | 0.454 | 0.466 | 0.468 | 0.498 | 0.500 | 0.499 | 0.487 | 0.837 |

## Threshold chosen on ICU, cross-validated over the 10 query groups

Per predictor and variant, the threshold with the best F1 on 9 groups is applied to the 10th; the cross-validated F1 pools the held-out groups, and the bootstrap (pairs) repeats the choice. Best on all pairs = picking the best column above (optimistic). 'vs arm A': paired difference with arm A choosing its own threshold the same way.

| predictor | variant | cross-validated F1 (95% CI) | best on all pairs | chosen in the folds | vs arm A (95% CI) |
|---|---|---|---|---|---|
| r2_fsdiff | fixed | 0.442 (0.401-0.476) | 0.05 0.448 | 0.05 x9, 0.2 x1 | -0.079 (-0.139 to -0.008) |
| r2_fsdiff | peak-relative | 0.445 (0.398-0.479) | peak x0.2 0.445 | peak x0.2 x10 | -0.035 (-0.120 to +0.023) |
| r2_fsdiff | either | 0.442 (0.398-0.479) | 0.05 0.448 | 0.05 x9, peak x0.2 x1 | -0.078 (-0.139 to -0.005) |
| r2_fsdiff_n0 | fixed | 0.338 (0.291-0.373) | 0.05 0.338 | 0.05 x10 | -0.183 (-0.240 to -0.117) |
| r2_fsdiff_n0 | peak-relative | 0.326 (0.278-0.362) | peak x0.1 0.326 | peak x0.1 x10 | -0.154 (-0.237 to -0.096) |
| r2_fsdiff_n0 | either | 0.338 (0.290-0.373) | 0.05 0.338 | 0.05 x10 | -0.183 (-0.242 to -0.114) |
| r2_memory | fixed | 0.451 (0.394-0.493) | 0.6 0.451 | 0.6 x10 | -0.069 (-0.129 to -0.003) |
| r2_memory | peak-relative | 0.446 (0.389-0.484) | peak x0.6 0.446 | peak x0.6 x10 | -0.035 (-0.118 to +0.016) |
| r2_memory | either | 0.451 (0.391-0.489) | 0.6 0.451 | 0.6 x10 | -0.069 (-0.134 to -0.003) |
| r2_dcama | fixed | 0.405 (0.364-0.449) | 0.2 0.415 | 0.2 x8, 0.1 x2 | -0.116 (-0.175 to -0.041) |
| r2_dcama | peak-relative | 0.416 (0.367-0.451) | peak x0.2 0.420 | peak x0.2 x9, peak x0.4 x1 | -0.065 (-0.151 to -0.001) |
| r2_dcama | either | 0.416 (0.363-0.450) | peak x0.2 0.420 | peak x0.2 x9, peak x0.4 x1 | -0.105 (-0.177 to -0.032) |
| r7_fsdiff | fixed | 0.476 (0.433-0.533) | 0.3 0.495 | 0.1 x4, 0.3 x4, 0.4 x2 | -0.045 (-0.097 to +0.040) |
| r7_fsdiff | peak-relative | 0.465 (0.429-0.532) | peak x0.4 0.493 | peak x0.4 x4, peak x0.1 x3, peak x0.3 x2, peak x0.5 x1 | -0.015 (-0.082 to +0.069) |
| r7_fsdiff | either | 0.473 (0.432-0.528) | 0.3 0.495 | 0.1 x4, 0.3 x3, 0.4 x2, peak x0.4 x1 | -0.047 (-0.099 to +0.043) |
| r7_fsdiff_n0 | fixed | 0.369 (0.316-0.415) | 0.05 0.369 | 0.05 x10 | -0.152 (-0.212 to -0.075) |
| r7_fsdiff_n0 | peak-relative | 0.371 (0.321-0.421) | peak x0.1 0.371 | peak x0.1 x10 | -0.109 (-0.184 to -0.046) |
| r7_fsdiff_n0 | either | 0.363 (0.318-0.420) | peak x0.1 0.371 | peak x0.1 x7, 0.05 x3 | -0.157 (-0.208 to -0.075) |
| r7_memory | fixed | 0.499 (0.433-0.540) | 0.2 0.499 | 0.2 x10 | -0.021 (-0.093 to +0.041) |
| r7_memory | peak-relative | 0.467 (0.431-0.532) | peak x0.1 0.492 | peak x0.1 x7, peak x0.3 x2, peak x0.2 x1 | -0.013 (-0.079 to +0.063) |
| r7_memory | either | 0.490 (0.430-0.534) | 0.2 0.499 | 0.2 x9, peak x0.1 x1 | -0.031 (-0.095 to +0.040) |
| r7_dcama | fixed | 0.518 (0.461-0.552) | 0.05 0.518 | 0.05 x10 | -0.002 (-0.071 to +0.062) |
| r7_dcama | peak-relative | 0.513 (0.453-0.552) | peak x0.1 0.513 | peak x0.1 x10 | +0.033 (-0.057 to +0.089) |
| r7_dcama | either | 0.518 (0.459-0.553) | 0.05 0.518 | 0.05 x10 | -0.002 (-0.070 to +0.065) |
| r7n_fsdiff | fixed | 0.443 (0.411-0.516) | 0.3 0.466 | 0.5 x4, 0.05 x3, 0.3 x2, 0.2 x1 | -0.078 (-0.121 to +0.016) |
| r7n_fsdiff | peak-relative | 0.458 (0.411-0.511) | peak x0.3 0.471 | peak x0.3 x8, peak x0.6 x1, peak x0.1 x1 | -0.023 (-0.103 to +0.043) |
| r7n_fsdiff | either | 0.453 (0.409-0.514) | peak x0.3 0.471 | peak x0.3 x7, 0.5 x2, peak x0.1 x1 | -0.067 (-0.122 to +0.017) |
| r7n_fsdiff_n0 | fixed | 0.424 (0.373-0.471) | 0.05 0.424 | 0.05 x10 | -0.096 (-0.156 to -0.029) |
| r7n_fsdiff_n0 | peak-relative | 0.411 (0.355-0.461) | peak x0.1 0.411 | peak x0.1 x10 | -0.069 (-0.151 to -0.009) |
| r7n_fsdiff_n0 | either | 0.424 (0.369-0.471) | 0.05 0.424 | 0.05 x10 | -0.096 (-0.156 to -0.027) |
| r7n_memory | fixed | 0.478 (0.425-0.522) | 0.1 0.478 | 0.1 x10 | -0.043 (-0.102 to +0.026) |
| r7n_memory | peak-relative | 0.459 (0.392-0.507) | peak x0.2 0.459 | peak x0.2 x10 | -0.021 (-0.116 to +0.048) |
| r7n_memory | either | 0.478 (0.421-0.522) | 0.1 0.478 | 0.1 x10 | -0.043 (-0.105 to +0.034) |
| r7n_dcama | fixed | 0.458 (0.412-0.511) | 0.1 0.468 | 0.05 x5, 0.1 x5 | -0.062 (-0.122 to +0.018) |
| r7n_dcama | peak-relative | 0.449 (0.403-0.499) | peak x0.1 0.461 | peak x0.1 x9, peak x0.2 x1 | -0.031 (-0.106 to +0.036) |
| r7n_dcama | either | 0.458 (0.412-0.510) | 0.1 0.468 | 0.05 x5, 0.1 x5 | -0.062 (-0.123 to +0.021) |
| arm_a_supervised | fixed | 0.521 (0.450-0.573) | 0.6 0.521 | 0.6 x10 | - |
| arm_a_supervised | peak-relative | 0.480 (0.418-0.553) | peak x0.7 0.500 | peak x0.7 x4, peak x0.6 x3, peak x0.8 x3 | - |
| arm_a_supervised | either | 0.521 (0.448-0.573) | 0.6 0.521 | 0.6 x10 | - |

![F1 by threshold](thresholds.png)

## Scored area by fixed threshold

Mean fraction of the image in scored regions (|score| above the threshold, components > 250 px).

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| r2_fsdiff | 0.234 | 0.194 | 0.157 | 0.136 | 0.121 | 0.108 | 0.096 | 0.074 | 0.035 |
| r2_fsdiff_n0 | 0.071 | 0.057 | 0.046 | 0.041 | 0.038 | 0.034 | 0.031 | 0.026 | 0.013 |
| r2_memory | 0.313 | 0.254 | 0.198 | 0.165 | 0.140 | 0.118 | 0.097 | 0.065 | 0.022 |
| r2_dcama | 0.220 | 0.174 | 0.134 | 0.111 | 0.093 | 0.077 | 0.063 | 0.042 | 0.013 |
| r7_fsdiff | 0.249 | 0.200 | 0.153 | 0.127 | 0.108 | 0.092 | 0.077 | 0.051 | 0.020 |
| r7_fsdiff_n0 | 0.049 | 0.035 | 0.026 | 0.022 | 0.019 | 0.017 | 0.015 | 0.010 | 0.004 |
| r7_memory | 0.249 | 0.195 | 0.147 | 0.120 | 0.100 | 0.082 | 0.067 | 0.043 | 0.017 |
| r7_dcama | 0.288 | 0.233 | 0.179 | 0.144 | 0.119 | 0.097 | 0.077 | 0.049 | 0.019 |
| r7n_fsdiff | 0.233 | 0.187 | 0.145 | 0.121 | 0.103 | 0.088 | 0.072 | 0.049 | 0.021 |
| r7n_fsdiff_n0 | 0.071 | 0.050 | 0.037 | 0.031 | 0.027 | 0.024 | 0.021 | 0.015 | 0.007 |
| r7n_memory | 0.229 | 0.174 | 0.122 | 0.092 | 0.071 | 0.056 | 0.043 | 0.026 | 0.008 |
| r7n_dcama | 0.242 | 0.192 | 0.143 | 0.116 | 0.097 | 0.080 | 0.064 | 0.039 | 0.013 |
| arm_a_supervised | 0.235 | 0.208 | 0.180 | 0.163 | 0.149 | 0.137 | 0.125 | 0.107 | 0.082 |

## Confidence, sign and location (fixed threshold 0.75)

Inside = pixels any clinician marked; sign agreement = predicted pixels (> 0.5) inside single-sign marks with the clinicians' sign; in marks = scored pixels (> 0.75) inside any mark; F1 per sign pools the regions over the pairs.

| predictor | mean abs score inside / outside | inside > 0.5 / > 0.75 | outside > 0.5 / > 0.75 | sign agreement | scored in marks | F1 positive / negative findings | regions / pair (+ / - total) |
|---|---|---|---|---|---|---|---|
| r2_fsdiff | 0.378 / 0.067 | 0.376 / 0.273 | 0.059 / 0.038 | 0.763 | 0.561 | 0.427 / 0.365 | 2.68 (144 / 124) |
| r2_fsdiff_n0 | 0.138 / 0.020 | 0.135 / 0.107 | 0.018 / 0.013 | 0.766 | 0.574 | 0.295 / 0.284 | 1.80 (94 / 86) |
| r2_memory | 0.400 / 0.087 | 0.404 / 0.236 | 0.068 / 0.035 | 0.797 | 0.547 | 0.425 / 0.401 | 2.43 (143 / 100) |
| r2_dcama | 0.324 / 0.049 | 0.317 / 0.188 | 0.035 / 0.016 | 0.778 | 0.673 | 0.395 / 0.359 | 2.08 (136 / 72) |
| r7_fsdiff | 0.367 / 0.054 | 0.363 / 0.225 | 0.040 / 0.017 | 0.831 | 0.710 | 0.460 / 0.434 | 1.37 (70 / 67) |
| r7_fsdiff_n0 | 0.086 / 0.010 | 0.074 / 0.049 | 0.007 / 0.004 | 0.940 | 0.691 | 0.322 / 0.161 | 0.92 (74 / 18) |
| r7_memory | 0.318 / 0.057 | 0.304 / 0.176 | 0.040 / 0.017 | 0.835 | 0.657 | 0.437 / 0.340 | 1.27 (93 / 34) |
| r7_dcama | 0.346 / 0.072 | 0.330 / 0.182 | 0.052 / 0.021 | 0.863 | 0.627 | 0.416 / 0.371 | 1.22 (86 / 36) |
| r7n_fsdiff | 0.341 / 0.052 | 0.337 / 0.202 | 0.039 / 0.017 | 0.854 | 0.700 | 0.435 / 0.428 | 1.20 (68 / 52) |
| r7n_fsdiff_n0 | 0.114 / 0.014 | 0.099 / 0.063 | 0.009 / 0.006 | 0.925 | 0.673 | 0.339 / 0.171 | 0.80 (58 / 22) |
| r7n_memory | 0.252 / 0.045 | 0.211 / 0.112 | 0.026 / 0.010 | 0.832 | 0.674 | 0.324 / 0.312 | 0.72 (43 / 29) |
| r7n_dcama | 0.314 / 0.053 | 0.302 / 0.165 | 0.038 / 0.015 | 0.794 | 0.670 | 0.417 / 0.283 | 1.37 (104 / 33) |
| arm_a_supervised | 0.395 / 0.093 | 0.393 / 0.318 | 0.086 / 0.065 | 0.889 | 0.495 | 0.526 / 0.473 | 1.51 (85 / 66) |

![confidence](confidence.png)

## Pairs where r7_fsdiff (@0.3) and r7n_fsdiff (@0.3) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | r7_fsdiff | r7n_fsdiff | difference |
|---|---|---|---|
| pair94 | 0.60 | 0.00 | +0.60 |
| pair59 | 0.40 | 0.00 | +0.40 |
| pair62 | 0.39 | 0.00 | +0.39 |
| pair23 | 0.69 | 0.33 | +0.36 |
| pair66 | 0.36 | 0.00 | +0.36 |
| pair81 | 0.90 | 0.56 | +0.34 |
| pair26 | 0.93 | 0.63 | +0.30 |
| pair92 | 0.55 | 0.26 | +0.29 |
| pair60 | 0.38 | 0.10 | +0.28 |
| pair21 | 0.57 | 0.29 | +0.28 |
| pair3 | 0.06 | 0.22 | -0.16 |
| pair2 | 0.37 | 0.55 | -0.18 |
| pair85 | 0.56 | 0.77 | -0.21 |
| pair30 | 0.57 | 0.80 | -0.23 |
| pair6 | 0.36 | 0.60 | -0.24 |
| pair46 | 0.28 | 0.53 | -0.25 |
| pair69 | 0.44 | 0.70 | -0.26 |
| pair83 | 0.72 | 1.00 | -0.28 |
| pair70 | 0.51 | 0.81 | -0.30 |
| pair22 | 0.37 | 0.77 | -0.40 |

## Pairs where r7_memory (@0.2) and r7n_memory (@0.1) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | r7_memory | r7n_memory | difference |
|---|---|---|---|
| pair45 | 0.57 | 0.00 | +0.57 |
| pair53 | 0.85 | 0.46 | +0.39 |
| pair83 | 0.93 | 0.56 | +0.37 |
| pair100 | 0.73 | 0.41 | +0.33 |
| pair20 | 0.71 | 0.41 | +0.31 |
| pair54 | 0.40 | 0.13 | +0.27 |
| pair88 | 0.80 | 0.57 | +0.23 |
| pair42 | 0.42 | 0.23 | +0.19 |
| pair58 | 0.77 | 0.57 | +0.19 |
| pair52 | 0.80 | 0.62 | +0.18 |
| pair73 | 0.30 | 0.40 | -0.10 |
| pair46 | 0.26 | 0.37 | -0.11 |
| pair29 | 0.69 | 0.82 | -0.13 |
| pair70 | 0.71 | 0.85 | -0.14 |
| pair71 | 0.47 | 0.62 | -0.15 |
| pair16 | 0.43 | 0.59 | -0.16 |
| pair9 | 0.75 | 0.92 | -0.17 |
| pair33 | 0.28 | 0.47 | -0.19 |
| pair49 | 0.25 | 0.44 | -0.19 |
| pair32 | 0.39 | 0.63 | -0.23 |

## Pairs where r7_dcama (@0.05) and r7n_dcama (@0.1) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | r7_dcama | r7n_dcama | difference |
|---|---|---|---|
| pair36 | 0.42 | 0.00 | +0.42 |
| pair62 | 0.48 | 0.08 | +0.40 |
| pair32 | 0.87 | 0.49 | +0.37 |
| pair98 | 0.55 | 0.25 | +0.30 |
| pair66 | 0.72 | 0.42 | +0.30 |
| pair49 | 0.59 | 0.29 | +0.29 |
| pair63 | 0.95 | 0.69 | +0.26 |
| pair33 | 0.52 | 0.26 | +0.26 |
| pair26 | 0.63 | 0.38 | +0.25 |
| pair75 | 0.44 | 0.19 | +0.25 |
| pair1 | 0.34 | 0.44 | -0.10 |
| pair5 | 0.49 | 0.59 | -0.11 |
| pair60 | 0.37 | 0.50 | -0.13 |
| pair34 | 0.48 | 0.62 | -0.13 |
| pair14 | 0.16 | 0.30 | -0.14 |
| pair56 | 0.33 | 0.50 | -0.17 |
| pair28 | 0.75 | 1.00 | -0.25 |
| pair69 | 0.70 | 1.00 | -0.30 |
| pair8 | 0.63 | 0.93 | -0.30 |
| pair4 | 0.49 | 0.82 | -0.33 |

## Pairs where r2_dcama (@0.2) and r7_dcama (@0.05) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | r2_dcama | r7_dcama | difference |
|---|---|---|---|
| pair4 | 0.86 | 0.49 | +0.37 |
| pair20 | 0.93 | 0.71 | +0.22 |
| pair72 | 0.49 | 0.27 | +0.22 |
| pair82 | 0.45 | 0.24 | +0.21 |
| pair34 | 0.66 | 0.48 | +0.18 |
| pair16 | 0.42 | 0.27 | +0.16 |
| pair14 | 0.30 | 0.16 | +0.14 |
| pair92 | 0.52 | 0.39 | +0.13 |
| pair40 | 0.56 | 0.44 | +0.12 |
| pair43 | 0.43 | 0.33 | +0.11 |
| pair32 | 0.51 | 0.87 | -0.35 |
| pair67 | 0.44 | 0.87 | -0.43 |
| pair99 | 0.07 | 0.50 | -0.43 |
| pair39 | 0.50 | 0.93 | -0.44 |
| pair66 | 0.28 | 0.72 | -0.44 |
| pair53 | 0.54 | 1.00 | -0.46 |
| pair91 | 0.48 | 0.95 | -0.47 |
| pair100 | 0.22 | 0.73 | -0.51 |
| pair63 | 0.39 | 0.95 | -0.56 |
| pair52 | 0.43 | 1.00 | -0.57 |
