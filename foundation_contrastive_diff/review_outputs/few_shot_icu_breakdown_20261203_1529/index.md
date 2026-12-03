# ICU-100 breakdown: thresholds, and why the runs differ

Supports: clinicians' marks of >= 1 of 5 from the other query groups, n = 16, mean map of 5 draws (the maps of the review panels). F1 = the review's one-to-many F1: region counts pooled over the 100 pairs, mean of the five clinicians, components > 250 px. 'Marks' = union of all clinicians' marks of the pair (mean 0.156 of the image).

Heads: r2_dcama = dcama of run_few_shot_6_9_12 (epoch 12); r2_fsdiff = fsdiff of run_few_shot_6_9_12 (epoch 22); r2_memory = memory of run_few_shot_6_9_12 (epoch 16); c_dcama_bool = dcama_boolean of run_few_shot_6_9_12_combined (epoch 15); c_fsdiff_bool = fsdiff_boolean of run_few_shot_6_9_12_combined (epoch 15); c_memory_bool = memory_boolean of run_few_shot_6_9_12_combined (epoch 11); c_dcama_cont = dcama_continuous of run_few_shot_6_9_12_combined (epoch 15); r6_dcama_cont = dcama_continuous of run_few_shot_6_9_12_run6_coarse_union (epoch 12); r6_memory_cont = memory_continuous of run_few_shot_6_9_12_run6_coarse_union (epoch 16)

## F1 by fixed threshold of |score|

0.75 was tuned for arm A. 'Mean' = mean F1 over the thresholds (a threshold-free summary).

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 | best | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r2_dcama | 0.395 | 0.412 | 0.406 | 0.410 | 0.414 | 0.398 | 0.400 | 0.385 | 0.324 | 0.414 @0.4 | 0.394 |
| r2_fsdiff | 0.443 | 0.437 | 0.435 | 0.439 | 0.431 | 0.440 | 0.428 | 0.410 | 0.392 | 0.443 @0.05 | 0.428 |
| r2_fsdiff_n0 | 0.340 | 0.324 | 0.316 | 0.315 | 0.308 | 0.304 | 0.294 | 0.290 | 0.244 | 0.340 @0.05 | 0.304 |
| r2_memory | 0.388 | 0.396 | 0.424 | 0.434 | 0.435 | 0.442 | 0.444 | 0.419 | 0.319 | 0.444 @0.6 | 0.411 |
| c_dcama_bool | 0.408 | 0.392 | 0.403 | 0.394 | 0.391 | 0.389 | 0.370 | 0.351 | 0.252 | 0.408 @0.05 | 0.372 |
| c_fsdiff_bool | 0.353 | 0.364 | 0.360 | 0.356 | 0.357 | 0.353 | 0.343 | 0.345 | 0.229 | 0.364 @0.1 | 0.340 |
| c_fsdiff_bool_n0 | 0.304 | 0.292 | 0.294 | 0.290 | 0.304 | 0.299 | 0.301 | 0.266 | 0.159 | 0.304 @0.05 | 0.279 |
| c_memory_bool | 0.368 | 0.369 | 0.361 | 0.356 | 0.331 | 0.309 | 0.265 | 0.206 | 0.127 | 0.369 @0.1 | 0.299 |
| c_dcama_cont | 0.372 | 0.374 | 0.385 | 0.384 | 0.388 | 0.389 | 0.375 | 0.344 | 0.295 | 0.389 @0.5 | 0.367 |
| r6_dcama_cont | 0.350 | 0.354 | 0.342 | 0.319 | 0.304 | 0.280 | 0.284 | 0.233 | 0.124 | 0.354 @0.1 | 0.288 |
| r6_memory_cont | 0.372 | 0.365 | 0.347 | 0.335 | 0.322 | 0.301 | 0.296 | 0.274 | 0.166 | 0.372 @0.05 | 0.309 |
| arm_a_supervised | 0.460 | 0.449 | 0.471 | 0.480 | 0.497 | 0.488 | 0.519 | 0.505 | 0.477 | 0.519 @0.6 | 0.483 |

## F1 by threshold relative to each map's own peak

Each map is divided by its own maximum |score| before thresholding, so a head (or an image) with weaker scores is not penalised for it. Mean peak |score| per predictor in the last column.

| predictor | x0.1 | x0.2 | x0.3 | x0.4 | x0.5 | x0.6 | x0.7 | x0.8 | x0.9 | mean peak |
|---|---|---|---|---|---|---|---|---|---|---|
| r2_dcama | 0.416 | 0.407 | 0.409 | 0.411 | 0.402 | 0.394 | 0.394 | 0.380 | 0.374 | 0.925 |
| r2_fsdiff | 0.442 | 0.437 | 0.438 | 0.425 | 0.435 | 0.429 | 0.417 | 0.411 | 0.400 | 0.958 |
| r2_fsdiff_n0 | 0.325 | 0.313 | 0.315 | 0.309 | 0.307 | 0.297 | 0.292 | 0.296 | 0.257 | 0.906 |
| r2_memory | 0.396 | 0.421 | 0.432 | 0.434 | 0.448 | 0.448 | 0.432 | 0.418 | 0.381 | 0.940 |
| c_dcama_bool | 0.395 | 0.399 | 0.392 | 0.396 | 0.387 | 0.373 | 0.368 | 0.353 | 0.324 | 0.891 |
| c_fsdiff_bool | 0.361 | 0.361 | 0.356 | 0.352 | 0.361 | 0.351 | 0.360 | 0.350 | 0.313 | 0.910 |
| c_fsdiff_bool_n0 | 0.300 | 0.293 | 0.290 | 0.297 | 0.296 | 0.306 | 0.296 | 0.270 | 0.244 | 0.863 |
| c_memory_bool | 0.380 | 0.364 | 0.359 | 0.345 | 0.337 | 0.313 | 0.295 | 0.264 | 0.232 | 0.806 |
| c_dcama_cont | 0.376 | 0.384 | 0.379 | 0.388 | 0.379 | 0.386 | 0.362 | 0.345 | 0.328 | 0.926 |
| r6_dcama_cont | 0.346 | 0.354 | 0.336 | 0.314 | 0.308 | 0.292 | 0.277 | 0.263 | 0.207 | 0.798 |
| r6_memory_cont | 0.367 | 0.365 | 0.352 | 0.335 | 0.320 | 0.316 | 0.297 | 0.288 | 0.254 | 0.789 |
| arm_a_supervised | 0.454 | 0.454 | 0.454 | 0.467 | 0.468 | 0.499 | 0.499 | 0.498 | 0.489 | 0.837 |

## Threshold chosen on ICU, cross-validated over the 10 query groups

Per predictor and variant, the threshold with the best F1 on 9 groups is applied to the 10th; the cross-validated F1 pools the held-out groups, and the bootstrap (pairs) repeats the choice. Best on all pairs = picking the best column above (optimistic). 'vs arm A': paired difference with arm A choosing its own threshold the same way.

| predictor | variant | cross-validated F1 (95% CI) | best on all pairs | chosen in the folds | vs arm A (95% CI) |
|---|---|---|---|---|---|
| r2_dcama | fixed | 0.393 (0.361-0.451) | 0.4 0.414 | 0.4 x5, 0.1 x4, 0.3 x1 | -0.126 (-0.175 to -0.030) |
| r2_dcama | peak-relative | 0.409 (0.357-0.443) | peak x0.1 0.416 | peak x0.1 x9, peak x0.3 x1 | -0.073 (-0.157 to -0.005) |
| r2_dcama | either | 0.396 (0.358-0.448) | peak x0.1 0.416 | peak x0.1 x6, 0.4 x3, 0.3 x1 | -0.123 (-0.177 to -0.032) |
| r2_fsdiff | fixed | 0.438 (0.395-0.474) | 0.05 0.443 | 0.05 x9, 0.5 x1 | -0.081 (-0.139 to -0.004) |
| r2_fsdiff | peak-relative | 0.437 (0.392-0.477) | peak x0.1 0.442 | peak x0.1 x9, peak x0.3 x1 | -0.045 (-0.124 to +0.029) |
| r2_fsdiff | either | 0.430 (0.395-0.476) | 0.05 0.443 | 0.05 x6, peak x0.1 x3, 0.5 x1 | -0.089 (-0.140 to +0.002) |
| r2_fsdiff_n0 | fixed | 0.340 (0.295-0.375) | 0.05 0.340 | 0.05 x10 | -0.179 (-0.239 to -0.111) |
| r2_fsdiff_n0 | peak-relative | 0.325 (0.276-0.363) | peak x0.1 0.325 | peak x0.1 x10 | -0.157 (-0.235 to -0.088) |
| r2_fsdiff_n0 | either | 0.340 (0.292-0.375) | 0.05 0.340 | 0.05 x10 | -0.179 (-0.237 to -0.109) |
| r2_memory | fixed | 0.435 (0.387-0.487) | 0.6 0.444 | 0.6 x8, 0.5 x2 | -0.084 (-0.137 to -0.003) |
| r2_memory | peak-relative | 0.441 (0.394-0.492) | peak x0.5 0.448 | peak x0.5 x6, peak x0.6 x4 | -0.041 (-0.109 to +0.033) |
| r2_memory | either | 0.441 (0.393-0.488) | peak x0.5 0.448 | peak x0.5 x6, peak x0.6 x4 | -0.078 (-0.130 to +0.005) |
| c_dcama_bool | fixed | 0.402 (0.360-0.437) | 0.05 0.408 | 0.05 x9, 0.2 x1 | -0.117 (-0.182 to -0.046) |
| c_dcama_bool | peak-relative | 0.383 (0.350-0.433) | peak x0.2 0.399 | peak x0.2 x6, peak x0.4 x3, peak x0.1 x1 | -0.098 (-0.163 to -0.018) |
| c_dcama_bool | either | 0.402 (0.357-0.435) | 0.05 0.408 | 0.05 x9, 0.2 x1 | -0.117 (-0.182 to -0.038) |
| c_fsdiff_bool | fixed | 0.357 (0.309-0.396) | 0.1 0.364 | 0.1 x9, 0.4 x1 | -0.162 (-0.226 to -0.084) |
| c_fsdiff_bool | peak-relative | 0.335 (0.309-0.401) | peak x0.2 0.361 | peak x0.2 x3, peak x0.5 x3, peak x0.1 x2, peak x0.7 x2 | -0.147 (-0.208 to -0.050) |
| c_fsdiff_bool | either | 0.337 (0.307-0.397) | 0.1 0.364 | 0.1 x4, peak x0.2 x2, peak x0.5 x2, peak x0.7 x2 | -0.182 (-0.228 to -0.082) |
| c_fsdiff_bool_n0 | fixed | 0.290 (0.257-0.352) | 0.05 0.304 | 0.05 x5, 0.4 x4, 0.6 x1 | -0.229 (-0.277 to -0.133) |
| c_fsdiff_bool_n0 | peak-relative | 0.306 (0.252-0.359) | peak x0.6 0.306 | peak x0.6 x10 | -0.176 (-0.256 to -0.103) |
| c_fsdiff_bool_n0 | either | 0.287 (0.256-0.356) | peak x0.6 0.306 | peak x0.6 x5, 0.05 x3, 0.4 x1, 0.6 x1 | -0.232 (-0.275 to -0.128) |
| c_memory_bool | fixed | 0.358 (0.319-0.402) | 0.1 0.369 | 0.1 x7, 0.05 x3 | -0.161 (-0.220 to -0.074) |
| c_memory_bool | peak-relative | 0.380 (0.340-0.418) | peak x0.1 0.380 | peak x0.1 x10 | -0.101 (-0.177 to -0.029) |
| c_memory_bool | either | 0.380 (0.328-0.416) | peak x0.1 0.380 | peak x0.1 x10 | -0.139 (-0.208 to -0.062) |
| c_dcama_cont | fixed | 0.368 (0.331-0.428) | 0.5 0.389 | 0.5 x7, 0.4 x1, 0.2 x1, 0.3 x1 | -0.151 (-0.202 to -0.061) |
| c_dcama_cont | peak-relative | 0.370 (0.334-0.427) | peak x0.4 0.388 | peak x0.4 x5, peak x0.6 x4, peak x0.2 x1 | -0.111 (-0.176 to -0.026) |
| c_dcama_cont | either | 0.363 (0.330-0.427) | 0.5 0.389 | 0.5 x5, peak x0.4 x2, 0.2 x1, 0.3 x1, peak x0.6 x1 | -0.156 (-0.195 to -0.060) |
| r6_dcama_cont | fixed | 0.344 (0.304-0.388) | 0.1 0.354 | 0.1 x8, 0.05 x2 | -0.175 (-0.236 to -0.089) |
| r6_dcama_cont | peak-relative | 0.354 (0.304-0.397) | peak x0.2 0.354 | peak x0.2 x10 | -0.128 (-0.209 to -0.052) |
| r6_dcama_cont | either | 0.336 (0.303-0.395) | 0.1 0.354 | peak x0.2 x4, 0.1 x4, 0.05 x2 | -0.183 (-0.235 to -0.083) |
| r6_memory_cont | fixed | 0.372 (0.324-0.415) | 0.05 0.372 | 0.05 x10 | -0.147 (-0.214 to -0.067) |
| r6_memory_cont | peak-relative | 0.355 (0.313-0.413) | peak x0.1 0.367 | peak x0.1 x7, peak x0.2 x3 | -0.127 (-0.200 to -0.043) |
| r6_memory_cont | either | 0.365 (0.314-0.419) | 0.05 0.372 | 0.05 x9, peak x0.2 x1 | -0.154 (-0.217 to -0.059) |
| arm_a_supervised | fixed | 0.519 (0.445-0.573) | 0.6 0.519 | 0.6 x10 | - |
| arm_a_supervised | peak-relative | 0.482 (0.408-0.549) | peak x0.6 0.499 | peak x0.6 x5, peak x0.7 x4, peak x0.8 x1 | - |
| arm_a_supervised | either | 0.519 (0.440-0.572) | 0.6 0.519 | 0.6 x10 | - |

![F1 by threshold](thresholds.png)

## Scored area by fixed threshold

Mean fraction of the image in scored regions (|score| above the threshold, components > 250 px).

| predictor | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| r2_dcama | 0.217 | 0.172 | 0.132 | 0.109 | 0.092 | 0.077 | 0.064 | 0.042 | 0.014 |
| r2_fsdiff | 0.230 | 0.191 | 0.154 | 0.134 | 0.119 | 0.105 | 0.093 | 0.071 | 0.034 |
| r2_fsdiff_n0 | 0.071 | 0.057 | 0.046 | 0.041 | 0.038 | 0.034 | 0.031 | 0.026 | 0.013 |
| r2_memory | 0.308 | 0.250 | 0.195 | 0.163 | 0.139 | 0.119 | 0.099 | 0.066 | 0.023 |
| c_dcama_bool | 0.258 | 0.203 | 0.146 | 0.112 | 0.086 | 0.065 | 0.047 | 0.026 | 0.009 |
| c_fsdiff_bool | 0.215 | 0.171 | 0.129 | 0.104 | 0.084 | 0.067 | 0.051 | 0.027 | 0.009 |
| c_fsdiff_bool_n0 | 0.080 | 0.062 | 0.049 | 0.043 | 0.038 | 0.033 | 0.027 | 0.016 | 0.004 |
| c_memory_bool | 0.265 | 0.194 | 0.124 | 0.086 | 0.060 | 0.041 | 0.027 | 0.012 | 0.002 |
| c_dcama_cont | 0.285 | 0.234 | 0.175 | 0.136 | 0.106 | 0.081 | 0.061 | 0.036 | 0.013 |
| r6_dcama_cont | 0.211 | 0.153 | 0.101 | 0.074 | 0.056 | 0.043 | 0.031 | 0.016 | 0.004 |
| r6_memory_cont | 0.154 | 0.107 | 0.073 | 0.056 | 0.046 | 0.038 | 0.031 | 0.020 | 0.007 |
| arm_a_supervised | 0.235 | 0.208 | 0.180 | 0.163 | 0.149 | 0.137 | 0.125 | 0.107 | 0.082 |

## Confidence, sign and location (fixed threshold 0.75)

Inside = pixels any clinician marked; sign agreement = predicted pixels (> 0.5) inside single-sign marks with the clinicians' sign; in marks = scored pixels (> 0.75) inside any mark; F1 per sign pools the regions over the pairs.

| predictor | mean abs score inside / outside | inside > 0.5 / > 0.75 | outside > 0.5 / > 0.75 | sign agreement | scored in marks | F1 positive / negative findings | regions / pair (+ / - total) |
|---|---|---|---|---|---|---|---|
| r2_dcama | 0.323 / 0.048 | 0.315 / 0.189 | 0.034 / 0.016 | 0.776 | 0.679 | 0.394 / 0.370 | 2.04 (136 / 68) |
| r2_fsdiff | 0.374 / 0.065 | 0.370 / 0.267 | 0.057 / 0.036 | 0.765 | 0.569 | 0.439 / 0.376 | 2.63 (140 / 123) |
| r2_fsdiff_n0 | 0.138 / 0.020 | 0.135 / 0.107 | 0.018 / 0.013 | 0.766 | 0.574 | 0.295 / 0.284 | 1.80 (94 / 86) |
| r2_memory | 0.401 / 0.086 | 0.404 / 0.240 | 0.068 / 0.035 | 0.789 | 0.545 | 0.429 / 0.404 | 2.47 (146 / 101) |
| c_dcama_bool | 0.298 / 0.052 | 0.263 / 0.125 | 0.030 / 0.009 | 0.762 | 0.700 | 0.400 / 0.292 | 1.49 (79 / 70) |
| c_fsdiff_bool | 0.281 / 0.046 | 0.263 / 0.118 | 0.033 / 0.012 | 0.760 | 0.641 | 0.369 / 0.312 | 2.00 (114 / 86) |
| c_fsdiff_bool_n0 | 0.114 / 0.021 | 0.113 / 0.058 | 0.019 / 0.008 | 0.864 | 0.588 | 0.328 / 0.145 | 1.33 (103 / 30) |
| c_memory_bool | 0.220 / 0.049 | 0.150 / 0.049 | 0.021 / 0.005 | 0.749 | 0.644 | 0.259 / 0.111 | 0.94 (74 / 20) |
| c_dcama_cont | 0.339 / 0.063 | 0.305 / 0.150 | 0.039 / 0.015 | 0.754 | 0.653 | 0.376 / 0.287 | 2.21 (152 / 69) |
| r6_dcama_cont | 0.195 / 0.042 | 0.143 / 0.062 | 0.025 / 0.008 | 0.817 | 0.582 | 0.250 / 0.205 | 0.90 (67 / 23) |
| r6_memory_cont | 0.166 / 0.033 | 0.137 / 0.073 | 0.021 / 0.010 | 0.841 | 0.577 | 0.306 / 0.225 | 0.98 (65 / 33) |
| arm_a_supervised | 0.395 / 0.093 | 0.393 / 0.318 | 0.086 / 0.065 | 0.889 | 0.495 | 0.526 / 0.476 | 1.50 (85 / 65) |

![confidence](confidence.png)

## Pairs where r2_dcama (@0.4) and c_dcama_bool (@0.05) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | r2_dcama | c_dcama_bool | difference |
|---|---|---|---|
| pair83 | 1.00 | 0.53 | +0.47 |
| pair20 | 0.93 | 0.51 | +0.42 |
| pair90 | 0.47 | 0.07 | +0.41 |
| pair66 | 0.36 | 0.00 | +0.36 |
| pair62 | 0.32 | 0.00 | +0.32 |
| pair64 | 0.83 | 0.55 | +0.29 |
| pair24 | 0.66 | 0.39 | +0.27 |
| pair93 | 0.67 | 0.42 | +0.25 |
| pair13 | 0.93 | 0.70 | +0.23 |
| pair15 | 1.00 | 0.77 | +0.23 |
| pair59 | 0.08 | 0.27 | -0.19 |
| pair17 | 0.38 | 0.56 | -0.19 |
| pair16 | 0.31 | 0.56 | -0.25 |
| pair26 | 0.48 | 0.73 | -0.25 |
| pair23 | 0.15 | 0.40 | -0.26 |
| pair71 | 0.36 | 0.63 | -0.27 |
| pair98 | 0.23 | 0.52 | -0.30 |
| pair60 | 0.00 | 0.31 | -0.31 |
| pair31 | 0.20 | 0.62 | -0.42 |
| pair44 | 0.00 | 0.48 | -0.48 |

## Pairs where r2_fsdiff (@0.05) and c_fsdiff_bool (@0.1) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | r2_fsdiff | c_fsdiff_bool | difference |
|---|---|---|---|
| pair85 | 0.87 | 0.25 | +0.61 |
| pair11 | 0.70 | 0.14 | +0.56 |
| pair100 | 0.59 | 0.16 | +0.42 |
| pair62 | 0.39 | 0.00 | +0.39 |
| pair58 | 0.65 | 0.28 | +0.36 |
| pair66 | 0.34 | 0.00 | +0.34 |
| pair3 | 0.61 | 0.29 | +0.32 |
| pair4 | 0.86 | 0.55 | +0.31 |
| pair89 | 0.44 | 0.14 | +0.30 |
| pair69 | 0.50 | 0.21 | +0.29 |
| pair19 | 0.45 | 0.59 | -0.14 |
| pair60 | 0.12 | 0.27 | -0.15 |
| pair18 | 0.26 | 0.42 | -0.16 |
| pair26 | 0.39 | 0.63 | -0.25 |
| pair52 | 0.37 | 0.62 | -0.25 |
| pair76 | 0.35 | 0.64 | -0.29 |
| pair39 | 0.40 | 0.72 | -0.32 |
| pair56 | 0.33 | 0.67 | -0.33 |
| pair23 | 0.00 | 0.40 | -0.40 |
| pair81 | 0.34 | 0.90 | -0.56 |

## Pairs where c_dcama_cont (@0.5) and r6_dcama_cont (@0.1) differ most

Per-pair F1 (mean of the clinicians), each at its best fixed threshold.

| pair | c_dcama_cont | r6_dcama_cont | difference |
|---|---|---|---|
| pair83 | 0.87 | 0.36 | +0.51 |
| pair45 | 0.44 | 0.00 | +0.44 |
| pair6 | 0.52 | 0.13 | +0.39 |
| pair46 | 0.37 | 0.00 | +0.37 |
| pair30 | 0.52 | 0.18 | +0.34 |
| pair52 | 0.80 | 0.47 | +0.33 |
| pair91 | 0.96 | 0.66 | +0.30 |
| pair51 | 0.93 | 0.63 | +0.30 |
| pair27 | 0.48 | 0.20 | +0.28 |
| pair64 | 0.66 | 0.40 | +0.26 |
| pair38 | 0.23 | 0.47 | -0.23 |
| pair55 | 0.08 | 0.35 | -0.27 |
| pair21 | 0.06 | 0.33 | -0.27 |
| pair97 | 0.06 | 0.33 | -0.27 |
| pair85 | 0.00 | 0.29 | -0.29 |
| pair61 | 0.17 | 0.49 | -0.32 |
| pair60 | 0.06 | 0.38 | -0.32 |
| pair23 | 0.33 | 0.69 | -0.36 |
| pair25 | 0.33 | 0.73 | -0.41 |
| pair26 | 0.48 | 0.93 | -0.45 |
